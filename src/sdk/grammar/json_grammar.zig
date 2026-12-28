//! Streaming JSON grammar state machine constrained by a `json_schema.Schema`.
//!
//! Architecture
//! ============
//! The grammar holds live Configs, each a stack of Frames. Each Frame represents
//! an in-progress JSON value being parsed against a schema node. Bytes are fed in
//! one-at-a-time via `acceptByte`. The `allowedBytes` query enumerates which next
//! bytes would not be rejected — this is what the token-mask layer uses to filter
//! the LLM's vocabulary.
//!
//! Snapshots support speculative lookahead: the token-mask builder simulates each
//! candidate token's bytes through the grammar from a snapshot, accepting/rejecting
//! the token without permanently advancing real state.
//!
//! Schema construct support
//! ========================
//! Enforced strictly:
//!   * JSON syntax (RFC 8259), including \uXXXX escapes and control-char rejection
//!   * `type`: object/array/string/number/integer/boolean/null
//!   * `properties` + `required` + `additionalProperties: false`
//!   * `minProperties` / `maxProperties`
//!   * `items` (homogeneous arrays)
//!   * `enum` / `const` (prefix-matched against canonical JSON encoding)
//!   * `minItems` / `maxItems`
//!   * `minLength` / `maxLength` on strings
//!   * `$ref` to a local pointer (resolved in json_schema.zig; others relax to any)
//!   * union alternatives, including same-type branches and child constraints
//! Best-effort (relaxed) — accept any valid JSON value, rely on prompt for shape:
//!   * `pattern`, `minimum`, `maximum`, `exclusiveMinimum/Maximum` — soft prompt-only
//! The schema IR treats `oneOf` as a union, not an exclusive-match assertion.
//! Branches consume the same bytes independently; invalid branches are removed
//! and equivalent parent states merge when a child value completes.

const std = @import("std");
const schema_mod = @import("json_schema.zig");

pub const Schema = schema_mod.Schema;
pub const Node = schema_mod.Node;
pub const Kind = schema_mod.Kind;

// ── ByteMask ──────────────────────────────────────────────────────────────────

pub const ByteMask = struct {
    bits: [4]u64 = @splat(0),

    pub fn empty() ByteMask {
        return .{};
    }

    pub fn full() ByteMask {
        return .{ .bits = .{ ~@as(u64, 0), ~@as(u64, 0), ~@as(u64, 0), ~@as(u64, 0) } };
    }

    pub fn add(self: *ByteMask, b: u8) void {
        self.bits[b >> 6] |= (@as(u64, 1) << @intCast(b & 63));
    }

    pub fn addRange(self: *ByteMask, lo: u8, hi: u8) void {
        var b: u16 = lo;
        while (b <= hi) : (b += 1) self.add(@intCast(b));
    }

    pub fn contains(self: *const ByteMask, b: u8) bool {
        return (self.bits[b >> 6] >> @intCast(b & 63)) & 1 == 1;
    }

    pub fn isEmpty(self: *const ByteMask) bool {
        return self.bits[0] == 0 and self.bits[1] == 0 and self.bits[2] == 0 and self.bits[3] == 0;
    }
};

fn isWs(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\n' or b == '\r';
}

// ── Frame state types ─────────────────────────────────────────────────────────

const StringPhase = enum { content, after_backslash, unicode_hex };

const StringState = struct {
    byte_count: u32 = 0,
    phase: StringPhase = .content,
    hex_remaining: u3 = 0,
};

const NumberPhase = enum {
    after_minus,
    leading_zero,
    int_digits,
    after_dot,
    frac_digits,
    after_exp,
    after_exp_sign,
    exp_digits,
};

const NumberState = struct {
    phase: NumberPhase,
};

const ObjectPhase = enum {
    expect_first_key_or_close,
    expect_key, // after `,`
    in_key,
    after_key,
    expect_value,
    after_value,
};

const ObjectState = struct {
    phase: ObjectPhase,
    count: u32 = 0,
    /// Bitset of property indices already seen (max 64 properties).
    seen: u64 = 0,
    /// Buffered key being typed.
    key_buf: [256]u8 = undefined,
    key_len: u32 = 0,
    /// Resolved during `:` handling: index of property whose value we're about to read,
    /// or null for an additional-property (free-form key).
    current_prop: ?u32 = null,
};

const ArrayPhase = enum {
    expect_first_value_or_close,
    expect_value,
    after_value,
};

const ArrayState = struct {
    phase: ArrayPhase,
    count: u32 = 0,
};

const EnumState = struct {
    /// Bitset of enum_values still alive after the prefix typed so far (max 64).
    alive: u64,
    byte_count: u32 = 0,
};

const KeywordState = struct {
    target: []const u8,
    pos: u8,
};

const FrameSub = union(enum) {
    expect_value,
    in_string: StringState,
    in_number: NumberState,
    in_object: ObjectState,
    in_array: ArrayState,
    in_enum: EnumState,
    in_keyword: KeywordState,
    accepted,
};

const Frame = struct {
    schema: *const Node,
    sub: FrameSub,
};

// ── Grammar ───────────────────────────────────────────────────────────────────

const MAX_STACK = 64;
/// Consecutive free-whitespace bytes the grammar admits between tokens.
pub const MAX_FREE_WS = 16;

pub const Grammar = struct {
    gpa: std.mem.Allocator,
    // Retain inactive stacks for token-mask probes; only the live prefix advances.
    configs: std.ArrayListUnmanaged(Config) = .empty,
    live: usize = 0,
    dead: bool = false,

    pub fn init(gpa: std.mem.Allocator, schema: *const Schema) !Grammar {
        var self: Grammar = .{ .gpa = gpa };
        errdefer self.deinit();
        const config = try Config.init(gpa, schema);
        self.configs.append(gpa, config) catch |err| {
            var owned = config;
            owned.deinit();
            return err;
        };
        self.live = 1;
        return self;
    }

    pub fn deinit(self: *Grammar) void {
        for (self.configs.items) |*config| config.deinit();
        self.configs.deinit(self.gpa);
    }

    pub fn isDead(self: *const Grammar) bool {
        return self.dead;
    }

    /// Only a completed reasoning transition may admit a bounded separator.
    pub fn allowLeadingSeparator(self: *Grammar) void {
        for (self.configs.items[0..self.live]) |*config| config.leading_separator = true;
    }

    pub fn isComplete(self: *const Grammar) bool {
        for (self.configs.items[0..self.live]) |*config| {
            if (config.isComplete()) return true;
        }
        return false;
    }

    /// Bounded failure context: first viable branch only; no user text or allocation.
    pub fn diagnosticState(self: *const Grammar) struct {
        live: usize,
        depth: usize = 0,
        state: []const u8 = "none",
        phase: []const u8 = "none",
        count: u32 = 0,
        whitespace: u16 = 0,
    } {
        var result: @TypeOf(self.diagnosticState()) = .{ .live = self.live };
        if (self.live == 0) return result;
        const config = &self.configs.items[0];
        result.depth = config.stack.items.len;
        result.whitespace = config.ws_run;
        const sub = config.stack.items[result.depth - 1].sub;
        result.state = @tagName(sub);
        switch (sub) {
            .in_string => |s| {
                result.phase = @tagName(s.phase);
                result.count = s.byte_count;
            },
            .in_array => |s| {
                result.phase = @tagName(s.phase);
                result.count = s.count;
            },
            .in_object => |s| {
                result.phase = @tagName(s.phase);
                result.count = s.count;
            },
            .in_number => |s| result.phase = @tagName(s.phase),
            else => {},
        }
        return result;
    }

    pub fn stringBodyRoom(self: *const Grammar) ?u32 {
        if (self.dead) return null;
        var room: u32 = 0;
        for (self.configs.items[0..self.live]) |*config| {
            room = @max(room, config.stringBodyRoom() orelse return null);
        }
        return room;
    }

    pub const Snapshot = struct {
        configs: []Config.Snapshot,
        dead: bool,
    };

    pub fn snapshot(self: *const Grammar) std.mem.Allocator.Error!Snapshot {
        const copies = try self.gpa.alloc(Config.Snapshot, self.live);
        var made: usize = 0;
        errdefer {
            for (copies[0..made]) |copy| self.gpa.free(copy.stack);
            self.gpa.free(copies);
        }
        for (self.configs.items[0..self.live], 0..) |*config, i| {
            copies[i] = try config.snapshot();
            made += 1;
        }
        return .{ .configs = copies, .dead = self.dead };
    }

    pub fn discardSnapshot(self: *const Grammar, snap: Snapshot) void {
        for (snap.configs) |copy| self.gpa.free(copy.stack);
        self.gpa.free(snap.configs);
    }

    pub fn restoreFrom(self: *Grammar, snap: Snapshot) std.mem.Allocator.Error!void {
        // A snapshot cannot have more configurations than the retained pool.
        for (snap.configs, 0..) |copy, i| try self.configs.items[i].restoreFrom(copy);
        self.live = snap.configs.len;
        self.dead = snap.dead;
    }

    pub fn allowedBytes(self: *Grammar) std.mem.Allocator.Error!ByteMask {
        var mask = ByteMask.empty();
        if (self.dead) return mask;
        const snap = try self.snapshot();
        defer self.discardSnapshot(snap);
        var b: u16 = 0;
        while (b < 256) : (b += 1) {
            try self.restoreFrom(snap);
            if (try self.acceptByteFast(@intCast(b))) mask.add(@intCast(b));
        }
        try self.restoreFrom(snap);
        return mask;
    }

    pub fn acceptByte(self: *Grammar, byte: u8) std.mem.Allocator.Error!bool {
        if (self.dead) return false;
        const snap = try self.snapshot();
        defer self.discardSnapshot(snap);
        const ok = try self.acceptByteFast(byte);
        if (!ok) try self.restoreFrom(snap);
        return ok;
    }

    pub fn acceptByteFast(self: *Grammar, byte: u8) std.mem.Allocator.Error!bool {
        if (self.dead) return false;
        const original_live = self.live;
        for (0..original_live) |i| try self.advanceConfig(i, byte, 0);
        self.compact();
        self.dead = self.live == 0;
        return !self.dead;
    }

    fn cloneConfig(self: *Grammar, index: usize) std.mem.Allocator.Error!usize {
        const next = self.live;
        if (next == self.configs.items.len) {
            try self.configs.append(self.gpa, .{
                .gpa = self.gpa,
                .schema = self.configs.items[index].schema,
                .stack = .empty,
            });
        }
        const source = &self.configs.items[index];
        const dest = &self.configs.items[next];
        dest.stack.clearRetainingCapacity();
        try dest.stack.appendSlice(self.gpa, source.stack.items);
        dest.schema = source.schema;
        dest.ws_run = source.ws_run;
        dest.leading_separator = source.leading_separator;
        dest.dead = false;
        self.live += 1;
        return next;
    }

    fn advanceConfig(self: *Grammar, index: usize, byte: u8, depth: usize) std.mem.Allocator.Error!void {
        std.debug.assert(depth == 0);
        var path: [MAX_STACK]*const Node = undefined;
        try self.advanceConfigPath(index, byte, &path, 0);
    }

    fn advanceConfigPath(self: *Grammar, index: usize, byte: u8, path: *[MAX_STACK]*const Node, depth: usize) std.mem.Allocator.Error!void {
        if (depth >= MAX_STACK) {
            self.configs.items[index].dead = true;
            return;
        }
        switch (try self.configs.items[index].tryAdvance(byte)) {
            .consumed, .consumed_ws => {},
            .reject => self.configs.items[index].dead = true,
            .replay => unreachable,
            .fork => |fork| {
                // Revisiting a union before consuming this byte is a nonproductive
                // reference cycle. Sibling terminal branches still get a trial.
                for (path[0..depth]) |ancestor| {
                    if (ancestor == fork.schema) {
                        self.configs.items[index].dead = true;
                        return;
                    }
                }
                path[depth] = fork.schema;
                var first: ?*const Node = null;
                // Each sibling starts from the same parent, before any consumes the byte.
                const siblings_start = self.live;
                for (fork.schema.any_of_options) |option| {
                    if (!valueStartsWith(option, fork.byte)) continue;
                    if (first == null) {
                        first = option;
                    } else {
                        const sibling = try self.cloneConfig(index);
                        self.configs.items[sibling].top().schema = option;
                    }
                }
                const siblings_end = self.live;
                self.configs.items[index].top().schema = first orelse {
                    self.configs.items[index].dead = true;
                    return;
                };
                try self.advanceConfigPath(index, fork.byte, path, depth + 1);
                for (siblings_start..siblings_end) |sibling| {
                    try self.advanceConfigPath(sibling, fork.byte, path, depth + 1);
                }
            },
        }
    }

    fn compact(self: *Grammar) void {
        var kept: usize = 0;
        for (0..self.live) |i| {
            if (self.configs.items[i].dead) continue;
            var duplicate = false;
            for (self.configs.items[0..kept]) |*previous| {
                if (sameConfig(previous, &self.configs.items[i])) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) continue;
            std.mem.swap(Config, &self.configs.items[kept], &self.configs.items[i]);
            kept += 1;
        }
        self.live = kept;
    }
};

fn sameConfig(a: *const Config, b: *const Config) bool {
    if (a.ws_run != b.ws_run or a.leading_separator != b.leading_separator or a.stack.items.len != b.stack.items.len) return false;
    for (a.stack.items, b.stack.items) |left, right| {
        if (std.meta.activeTag(left.sub) != std.meta.activeTag(right.sub)) return false;
        if (left.sub != .accepted and left.schema != right.schema) return false;
        switch (left.sub) {
            .in_object => |o| {
                const p = right.sub.in_object;
                if (o.phase != p.phase or o.count != p.count or o.seen != p.seen or
                    o.current_prop != p.current_prop or o.key_len != p.key_len or
                    !std.mem.eql(u8, o.key_buf[0..o.key_len], p.key_buf[0..p.key_len])) return false;
            },
            .in_string => |s| if (!std.meta.eql(s, right.sub.in_string)) return false,
            .in_array => |s| if (!std.meta.eql(s, right.sub.in_array)) return false,
            .in_number => |s| if (!std.meta.eql(s, right.sub.in_number)) return false,
            .in_enum => |s| if (!std.meta.eql(s, right.sub.in_enum)) return false,
            .in_keyword => |s| {
                const t = right.sub.in_keyword;
                if (s.pos != t.pos or !std.mem.eql(u8, s.target, t.target)) return false;
            },
            .expect_value, .accepted => {},
        }
    }
    return true;
}

const Config = struct {
    gpa: std.mem.Allocator,
    schema: *const Schema,
    stack: std.ArrayListUnmanaged(Frame),
    /// Set true once all configurations have rejected and recovery is impossible.
    dead: bool = false,
    ws_run: u16 = 0,
    leading_separator: bool = false,

    pub fn init(gpa: std.mem.Allocator, schema: *const Schema) std.mem.Allocator.Error!Config {
        var g: Config = .{
            .gpa = gpa,
            .schema = schema,
            .stack = .empty,
        };
        try g.stack.append(gpa, .{ .schema = schema.root, .sub = .expect_value });
        return g;
    }

    pub fn deinit(self: *Config) void {
        self.stack.deinit(self.gpa);
    }

    pub fn isDead(self: *const Config) bool {
        return self.dead;
    }

    /// True once the root value has been fully parsed. (Trailing whitespace allowed.)
    pub fn isComplete(self: *const Config) bool {
        return self.stack.items.len == 1 and self.stack.items[0].sub == .accepted;
    }

    /// Bytes still admissible in the string body the next byte lands in
    /// (content phase, no escape in flight): `maxLength` minus what was typed,
    /// or `maxInt` when unbounded. Null in every other state.
    pub fn stringBodyRoom(self: *const Config) ?u32 {
        if (self.dead) return null;
        const frame = self.topConst();
        const s = switch (frame.sub) {
            .in_string => |st| st,
            else => return null,
        };
        if (s.phase != .content) return null;
        const max = frame.schema.str_max_len orelse return std.math.maxInt(u32);
        return max -| s.byte_count;
    }

    /// Internal: advance state by one byte. May replay (e.g., when a number ends
    /// before its actual terminator byte). Returns true on success, false on reject.
    fn tryAdvance(self: *Config, byte: u8) std.mem.Allocator.Error!StepResult {
        var b: u8 = byte;
        // Bounded replay loop: consume at most a few replays per input byte.
        var iter: u32 = 0;
        while (iter < 8) : (iter += 1) {
            const r = try advanceOne(self, b);
            switch (r) {
                .consumed, .consumed_ws => return r,
                .replay => |nb| b = nb,
                .fork, .reject => return r,
            }
        }
        return .reject;
    }

    // ── Snapshot / restore ────────────────────────────────────────────────────
    // A snapshot is a deep copy of the stack. We use it for both speculative
    // byte trials (in allowedBytes) and for token-mask probes by external callers.

    pub const Snapshot = struct {
        stack: []Frame, // owned
        dead: bool,
        ws_run: u16,
        leading_separator: bool,
    };

    pub fn snapshot(self: *const Config) std.mem.Allocator.Error!Snapshot {
        const copy = try self.gpa.dupe(Frame, self.stack.items);
        return .{ .stack = copy, .dead = self.dead, .ws_run = self.ws_run, .leading_separator = self.leading_separator };
    }

    pub fn restoreFrom(self: *Config, snap: Snapshot) std.mem.Allocator.Error!void {
        self.stack.clearRetainingCapacity();
        try self.stack.appendSlice(self.gpa, snap.stack);
        self.dead = snap.dead;
        self.ws_run = snap.ws_run;
        self.leading_separator = snap.leading_separator;
    }

    pub fn discardSnapshot(self: *const Config, snap: Snapshot) void {
        self.gpa.free(snap.stack);
    }

    fn top(self: *Config) *Frame {
        return &self.stack.items[self.stack.items.len - 1];
    }

    fn topConst(self: *const Config) *const Frame {
        return &self.stack.items[self.stack.items.len - 1];
    }
};

// ── Advance result ────────────────────────────────────────────────────────────

const StepResult = union(enum) {
    consumed,
    consumed_ws,
    replay: u8,
    fork: struct { schema: *const Node, byte: u8 },
    reject,
};

fn advanceOne(g: *Config, byte: u8) std.mem.Allocator.Error!StepResult {
    const r = try advanceOneInner(g, byte);
    if (r == .consumed) g.ws_run = 0;
    return r;
}

/// Free whitespace is capped per run: a masked model whose real argmax is
/// off-schema otherwise idles on whitespace until the loop guard cuts it.
fn freeWhitespace(g: *Config) StepResult {
    if (g.ws_run >= MAX_FREE_WS) return .reject;
    g.ws_run += 1;
    return .consumed_ws;
}

fn advanceOneInner(g: *Config, byte: u8) std.mem.Allocator.Error!StepResult {
    // Root padding is forbidden unless a reasoning transition admitted it;
    // nothing is admitted after the completed root value.
    if (g.stack.items.len == 0) return .reject;
    if (g.stack.items.len == 1 and g.topConst().sub == .accepted) return .reject;
    const before_root = g.stack.items.len == 1 and g.topConst().sub == .expect_value;
    // Free whitespace handling for between-token positions.
    if (isWs(byte) and (!before_root or g.leading_separator) and canAcceptFreeWhitespace(g.topConst())) {
        return freeWhitespace(g);
    }

    if (g.stack.items.len > MAX_STACK) {
        g.dead = true;
        return .reject;
    }

    const frame = g.top();
    return switch (frame.sub) {
        .expect_value => try stepExpectValue(g, byte),
        .in_string => try stepString(g, byte),
        .in_number => try stepNumber(g, byte),
        .in_object => try stepObject(g, byte),
        .in_array => try stepArray(g, byte),
        .in_enum => try stepEnum(g, byte),
        .in_keyword => try stepKeyword(g, byte),
        .accepted => .reject,
    };
}

fn canAcceptFreeWhitespace(frame: *const Frame) bool {
    return switch (frame.sub) {
        .expect_value, .accepted => true,
        .in_string, .in_keyword, .in_enum => false,
        .in_number => false,
        .in_object => |o| switch (o.phase) {
            .expect_first_key_or_close, .expect_key, .after_key, .expect_value, .after_value => true,
            .in_key => false,
        },
        .in_array => |a| switch (a.phase) {
            .expect_first_value_or_close, .expect_value, .after_value => true,
        },
    };
}

// ── expect_value dispatch ─────────────────────────────────────────────────────

fn stepExpectValue(g: *Config, byte: u8) std.mem.Allocator.Error!StepResult {
    const schema = g.top().schema;
    return switch (schema.kind) {
        .null_ => try startKeyword(g, byte, "null"),
        .boolean => switch (byte) {
            't' => try startKeyword(g, byte, "true"),
            'f' => try startKeyword(g, byte, "false"),
            else => .reject,
        },
        .integer, .number => startNumber(g, byte),
        .string => startString(g, byte),
        .array => startArray(g, byte),
        .object => startObject(g, byte),
        .enum_ => startEnum(g, byte),
        .any => blk: {
            // Relaxed: accept any valid JSON value here. A parsed `any` node
            // allows no extra keys, so swap in the free-form one and re-dispatch.
            g.top().schema = anyNode();
            break :blk try startAnyValue(g, byte);
        },
        .any_of => .{ .fork = .{ .schema = schema, .byte = byte } },
    };
}

fn valueStartsWith(node: *const Node, byte: u8) bool {
    var path: [MAX_STACK]*const Node = undefined;
    return valueStartsWithPath(node, byte, &path, 0);
}

fn valueStartsWithPath(node: *const Node, byte: u8, path: *[MAX_STACK]*const Node, depth: usize) bool {
    // A local $ref can revisit an anyOf without consuming a byte. That edge
    // adds no new opening type; inspect the other branches instead.
    if (depth >= path.len) return false;
    for (path[0..depth]) |ancestor| if (ancestor == node) return false;
    path[depth] = node;
    return switch (node.kind) {
        .any => true,
        .null_ => byte == 'n',
        .boolean => byte == 't' or byte == 'f',
        .integer, .number => byte == '-' or (byte >= '0' and byte <= '9'),
        .string => byte == '"',
        .array => byte == '[',
        .object => byte == '{',
        .enum_ => blk: {
            for (node.enum_values) |value| {
                if (value.json.len != 0 and value.json[0] == byte) break :blk true;
            }
            break :blk false;
        },
        .any_of => blk: {
            for (node.any_of_options) |option| {
                if (valueStartsWithPath(option, byte, path, depth + 1)) break :blk true;
            }
            break :blk false;
        },
    };
}

fn startAnyValue(g: *Config, byte: u8) std.mem.Allocator.Error!StepResult {
    return switch (byte) {
        '"' => startString(g, byte),
        '{' => startObject(g, byte),
        '[' => startArray(g, byte),
        't' => try startKeyword(g, byte, "true"),
        'f' => try startKeyword(g, byte, "false"),
        'n' => try startKeyword(g, byte, "null"),
        '-', '0'...'9' => startNumber(g, byte),
        else => .reject,
    };
}

// ── keyword (true/false/null) ─────────────────────────────────────────────────

fn startKeyword(g: *Config, byte: u8, target: []const u8) std.mem.Allocator.Error!StepResult {
    if (target.len == 0 or target[0] != byte) return .reject;
    g.top().sub = .{ .in_keyword = .{ .target = target, .pos = 1 } };
    if (target.len == 1) try popAccepted(g);
    return .consumed;
}

fn stepKeyword(g: *Config, byte: u8) std.mem.Allocator.Error!StepResult {
    var k = g.top().sub.in_keyword;
    if (k.pos >= k.target.len) return .reject;
    if (k.target[k.pos] != byte) return .reject;
    k.pos += 1;
    g.top().sub = .{ .in_keyword = k };
    if (k.pos == k.target.len) try popAccepted(g);
    return .consumed;
}

// ── string ────────────────────────────────────────────────────────────────────

fn startString(g: *Config, byte: u8) StepResult {
    if (byte != '"') return .reject;
    g.top().sub = .{ .in_string = .{} };
    return .consumed;
}

fn stepString(g: *Config, byte: u8) std.mem.Allocator.Error!StepResult {
    var s = g.top().sub.in_string;
    const schema = g.top().schema;

    switch (s.phase) {
        .content => {
            if (byte == '"') {
                if (schema.str_min_len) |min| if (s.byte_count < min) return .reject;
                try popAccepted(g);
                return .consumed;
            }
            if (byte == '\\') {
                // Every escape adds one to the length: at maxLength none can
                // finish and the mask would come back empty. `"` is the way out.
                if (schema.str_max_len) |max| if (s.byte_count >= max) return .reject;
                s.phase = .after_backslash;
                g.top().sub = .{ .in_string = s };
                return .consumed;
            }
            if (byte < 0x20) return .reject;
            if (schema.str_max_len) |max| if (s.byte_count >= max) return .reject;
            s.byte_count += 1;
            g.top().sub = .{ .in_string = s };
            return .consumed;
        },
        .after_backslash => {
            switch (byte) {
                '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => {
                    if (schema.str_max_len) |max| if (s.byte_count >= max) return .reject;
                    s.byte_count += 1;
                    s.phase = .content;
                    g.top().sub = .{ .in_string = s };
                    return .consumed;
                },
                'u' => {
                    s.phase = .unicode_hex;
                    s.hex_remaining = 4;
                    g.top().sub = .{ .in_string = s };
                    return .consumed;
                },
                else => return .reject,
            }
        },
        .unicode_hex => {
            const ok = (byte >= '0' and byte <= '9') or (byte >= 'a' and byte <= 'f') or (byte >= 'A' and byte <= 'F');
            if (!ok) return .reject;
            s.hex_remaining -= 1;
            if (s.hex_remaining == 0) {
                if (schema.str_max_len) |max| if (s.byte_count >= max) return .reject;
                s.byte_count += 1;
                s.phase = .content;
            }
            g.top().sub = .{ .in_string = s };
            return .consumed;
        },
    }
}

// ── number ────────────────────────────────────────────────────────────────────

fn startNumber(g: *Config, byte: u8) StepResult {
    var phase: NumberPhase = undefined;
    switch (byte) {
        '-' => phase = .after_minus,
        '0' => phase = .leading_zero,
        '1'...'9' => phase = .int_digits,
        else => return .reject,
    }
    g.top().sub = .{ .in_number = .{ .phase = phase } };
    return .consumed;
}

fn stepNumber(g: *Config, byte: u8) std.mem.Allocator.Error!StepResult {
    var n = g.top().sub.in_number;
    const integer_only = g.top().schema.kind == .integer;

    switch (n.phase) {
        .after_minus => switch (byte) {
            '0' => n.phase = .leading_zero,
            '1'...'9' => n.phase = .int_digits,
            else => return .reject,
        },
        .leading_zero => switch (byte) {
            '.' => {
                if (integer_only) return try numberEndAndReplay(g, byte);
                n.phase = .after_dot;
            },
            'e', 'E' => {
                if (integer_only) return try numberEndAndReplay(g, byte);
                n.phase = .after_exp;
            },
            else => return try numberEndAndReplay(g, byte),
        },
        .int_digits => switch (byte) {
            '0'...'9' => {},
            '.' => {
                if (integer_only) return try numberEndAndReplay(g, byte);
                n.phase = .after_dot;
            },
            'e', 'E' => {
                if (integer_only) return try numberEndAndReplay(g, byte);
                n.phase = .after_exp;
            },
            else => return try numberEndAndReplay(g, byte),
        },
        .after_dot => switch (byte) {
            '0'...'9' => n.phase = .frac_digits,
            else => return .reject,
        },
        .frac_digits => switch (byte) {
            '0'...'9' => {},
            'e', 'E' => n.phase = .after_exp,
            else => return try numberEndAndReplay(g, byte),
        },
        .after_exp => switch (byte) {
            '+', '-' => n.phase = .after_exp_sign,
            '0'...'9' => n.phase = .exp_digits,
            else => return .reject,
        },
        .after_exp_sign => switch (byte) {
            '0'...'9' => n.phase = .exp_digits,
            else => return .reject,
        },
        .exp_digits => switch (byte) {
            '0'...'9' => {},
            else => return try numberEndAndReplay(g, byte),
        },
    }
    g.top().sub = .{ .in_number = n };
    return .consumed;
}

fn numberEndAndReplay(g: *Config, byte: u8) std.mem.Allocator.Error!StepResult {
    const phase = g.top().sub.in_number.phase;
    switch (phase) {
        .after_minus, .after_dot, .after_exp, .after_exp_sign => return .reject,
        else => {},
    }
    try popAccepted(g);
    return .{ .replay = byte };
}

// ── enum ──────────────────────────────────────────────────────────────────────

fn startEnum(g: *Config, byte: u8) StepResult {
    const schema = g.top().schema;
    var alive: u64 = 0;
    var i: u32 = 0;
    while (i < 64 and i < schema.enum_values.len) : (i += 1) {
        const ev = schema.enum_values[i].json;
        if (ev.len > 0 and ev[0] == byte) alive |= (@as(u64, 1) << @intCast(i));
    }
    if (alive == 0) return .reject;
    g.top().sub = .{ .in_enum = .{ .alive = alive, .byte_count = 1 } };
    maybeCompleteEnum(g) catch unreachable;
    return .consumed;
}

fn stepEnum(g: *Config, byte: u8) std.mem.Allocator.Error!StepResult {
    var e = g.top().sub.in_enum;
    const schema = g.top().schema;
    var new_alive: u64 = 0;
    var i: u32 = 0;
    while (i < 64 and i < schema.enum_values.len) : (i += 1) {
        if ((e.alive >> @intCast(i)) & 1 == 0) continue;
        const ev = schema.enum_values[i].json;
        if (ev.len > e.byte_count and ev[e.byte_count] == byte) {
            new_alive |= (@as(u64, 1) << @intCast(i));
        }
    }
    if (new_alive == 0) return .reject;
    e.alive = new_alive;
    e.byte_count += 1;
    g.top().sub = .{ .in_enum = e };
    try maybeCompleteEnum(g);
    return .consumed;
}

fn maybeCompleteEnum(g: *Config) std.mem.Allocator.Error!void {
    if (g.top().sub != .in_enum) return;
    const e = g.top().sub.in_enum;
    const schema = g.top().schema;
    var i: u32 = 0;
    while (i < 64 and i < schema.enum_values.len) : (i += 1) {
        if ((e.alive >> @intCast(i)) & 1 == 0) continue;
        if (schema.enum_values[i].json.len == e.byte_count) {
            try popAccepted(g);
            return;
        }
    }
}

// ── object ────────────────────────────────────────────────────────────────────

fn startObject(g: *Config, byte: u8) StepResult {
    if (byte != '{') return .reject;
    g.top().sub = .{ .in_object = .{ .phase = .expect_first_key_or_close } };
    return .consumed;
}

fn stepObject(g: *Config, byte: u8) std.mem.Allocator.Error!StepResult {
    var o = g.top().sub.in_object;
    const schema = g.top().schema;

    switch (o.phase) {
        .expect_first_key_or_close, .expect_key => |phase| {
            if (phase == .expect_first_key_or_close and byte == '}') {
                if (!requiredAllSeen(schema, o.seen)) return .reject;
                if (schema.obj_min_properties) |min| if (o.count < min) return .reject;
                try popAccepted(g);
                return .consumed;
            }
            if (byte != '"') return .reject;
            if (!schema.obj_additional and allPropertiesSeen(schema, o.seen)) return .reject;
            if (schema.obj_max_properties) |max| if (o.count >= max) return .reject;
            o.phase = .in_key;
            o.key_len = 0;
            g.top().sub = .{ .in_object = o };
            return .consumed;
        },
        .in_key => {
            const optional_room = optionalPropertyRoom(schema, o);
            const excluded = o.seen | (if (optional_room) @as(u64, 0) else schema.obj_optional_mask);
            const additional = schema.obj_additional and optional_room;
            if (byte == '"') {
                const matched = matchPropertyName(schema, o.key_buf[0..o.key_len], excluded);
                if (matched.matched_index == null and !additional) return .reject;
                o.current_prop = matched.matched_index;
                o.phase = .after_key;
                g.top().sub = .{ .in_object = o };
                return .consumed;
            }
            if (byte < 0x20) return .reject;
            // Any byte may extend the key if (a) it could match an unseen property's
            // next char OR (b) additionalProperties is allowed (free-form key).
            const matches_property = keyByteMatchesProperty(schema, o.key_buf[0..o.key_len], excluded, byte);
            if (!matches_property and !additional) return .reject;
            if (o.key_len >= o.key_buf.len) return .reject;
            o.key_buf[o.key_len] = byte;
            o.key_len += 1;
            g.top().sub = .{ .in_object = o };
            return .consumed;
        },
        .after_key => {
            if (byte != ':') return .reject;
            o.phase = .expect_value;
            g.top().sub = .{ .in_object = o };
            return .consumed;
        },
        .expect_value => {
            const child_schema = if (o.current_prop) |idx|
                schema.obj_properties[idx].schema
            else
                anyNode();
            if (o.current_prop) |idx| {
                o.seen |= (@as(u64, 1) << @intCast(idx));
            }
            o.phase = .after_value;
            o.count += 1;
            g.top().sub = .{ .in_object = o };
            try g.stack.append(g.gpa, .{ .schema = child_schema, .sub = .expect_value });
            return .{ .replay = byte };
        },
        .after_value => {
            if (byte == ',') {
                if (schema.obj_max_properties) |max| if (o.count >= max) return .reject;
                // A comma promises another key. With additionalProperties off
                // and every declared property seen there is none, and the
                // expect_key state it leads to has no legal byte at all — an
                // empty mask, which the sampler cannot express. Reject here so
                // `}` stays the only way out.
                if (!schema.obj_additional and allPropertiesSeen(schema, o.seen)) return .reject;
                o.phase = .expect_key;
                g.top().sub = .{ .in_object = o };
                return .consumed;
            }
            if (byte == '}') {
                if (!requiredAllSeen(schema, o.seen)) return .reject;
                if (schema.obj_min_properties) |min| if (o.count < min) return .reject;
                try popAccepted(g);
                return .consumed;
            }
            return .reject;
        },
    }
}

/// Every declared property already used. With `additionalProperties:false`
/// this is the point where no further key can be opened. Bitmask compare, not
/// a loop: `stepObject` runs once per candidate TOKEN per generated token
/// inside `buildMask`, so anything here is on the mask-build hot path.
fn allPropertiesSeen(schema: *const Node, seen: u64) bool {
    const n = @min(schema.obj_properties.len, 64);
    const all: u64 = if (n == 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(n)) - 1;
    return (seen & all) == all;
}

fn optionalPropertyRoom(schema: *const Node, o: ObjectState) bool {
    const max = schema.obj_max_properties orelse return true;
    // Reserve slots for missing required keys without a property scan per byte.
    return @as(u64, o.count) + @popCount(schema.obj_required_mask & ~o.seen) < max;
}

const PropertyMatchResult = struct {
    matched_index: ?u32,
};

fn matchPropertyName(schema: *const Node, name: []const u8, seen: u64) PropertyMatchResult {
    for (schema.obj_properties, 0..) |p, i| {
        if (i >= 64) break;
        if (((seen >> @intCast(i)) & 1) != 0) continue;
        if (std.mem.eql(u8, p.name, name)) return .{ .matched_index = @intCast(i) };
    }
    return .{ .matched_index = null };
}

fn keyByteMatchesProperty(schema: *const Node, prefix: []const u8, seen: u64, byte: u8) bool {
    for (schema.obj_properties, 0..) |p, i| {
        if (i >= 64) break;
        if (((seen >> @intCast(i)) & 1) != 0) continue;
        if (p.name.len <= prefix.len) continue;
        if (!std.mem.startsWith(u8, p.name, prefix)) continue;
        if (p.name[prefix.len] == byte) return true;
    }
    return false;
}

fn requiredAllSeen(schema: *const Node, seen: u64) bool {
    for (schema.obj_properties, 0..) |p, i| {
        if (i >= 64) break;
        if (!p.required) continue;
        if (((seen >> @intCast(i)) & 1) == 0) return false;
    }
    return true;
}

// ── array ─────────────────────────────────────────────────────────────────────

fn startArray(g: *Config, byte: u8) StepResult {
    if (byte != '[') return .reject;
    g.top().sub = .{ .in_array = .{ .phase = .expect_first_value_or_close } };
    return .consumed;
}

fn stepArray(g: *Config, byte: u8) std.mem.Allocator.Error!StepResult {
    var a = g.top().sub.in_array;
    const schema = g.top().schema;

    switch (a.phase) {
        .expect_first_value_or_close => {
            if (byte == ']') {
                if (schema.arr_min_items) |min| if (a.count < min) return .reject;
                try popAccepted(g);
                return .consumed;
            }
            if (schema.arr_max_items) |max| if (a.count >= max) return .reject;
            a.phase = .after_value;
            a.count += 1;
            g.top().sub = .{ .in_array = a };
            const child = schema.arr_items orelse anyNode();
            try g.stack.append(g.gpa, .{ .schema = child, .sub = .expect_value });
            return .{ .replay = byte };
        },
        .expect_value => {
            if (schema.arr_max_items) |max| if (a.count >= max) return .reject;
            a.phase = .after_value;
            a.count += 1;
            g.top().sub = .{ .in_array = a };
            const child = schema.arr_items orelse anyNode();
            try g.stack.append(g.gpa, .{ .schema = child, .sub = .expect_value });
            return .{ .replay = byte };
        },
        .after_value => {
            if (byte == ',') {
                // At maxItems a comma leads to expect_value, which takes no
                // item: only whitespace, then an empty mask. `]` is the way out.
                if (schema.arr_max_items) |max| if (a.count >= max) return .reject;
                a.phase = .expect_value;
                g.top().sub = .{ .in_array = a };
                return .consumed;
            }
            if (byte == ']') {
                if (schema.arr_min_items) |min| if (a.count < min) return .reject;
                try popAccepted(g);
                return .consumed;
            }
            return .reject;
        },
    }
}

// ── helpers ───────────────────────────────────────────────────────────────────

fn popAccepted(g: *Config) std.mem.Allocator.Error!void {
    g.top().sub = .accepted;
    if (g.stack.items.len <= 1) return; // root accepted, leave on stack
    _ = g.stack.pop();
    // Parent state is already in its post-value phase (e.g., object.after_value);
    // it'll naturally handle the next byte.
}

/// A "no-constraints" schema node. Used when a sub-tree is unconstrained:
///   * inside `anyOf` (relaxed branch — see header doc)
///   * for objects with no `properties`
///   * for arrays with no `items`
///   * for additional-property values when `additionalProperties: true`
///
/// `obj_additional = true` so any property name is accepted; `arr_items = null`
/// so any items kind is accepted (recurses to `any` automatically).
fn anyNode() *const Node {
    const S = struct {
        const node: Node = .{ .kind = .any, .obj_additional = true };
    };
    return &S.node;
}

// ── Tests ─────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn parseSchema(gpa: std.mem.Allocator, src: []const u8) !Schema {
    const v = try std.json.parseFromSlice(std.json.Value, gpa, src, .{});
    defer v.deinit();
    return schema_mod.parse(gpa, v.value);
}

fn feed(g: *Grammar, input: []const u8) !void {
    for (input) |c| {
        const ok = try g.acceptByte(c);
        if (!ok) return error.GrammarRejected;
    }
}

test "grammar object alternatives preserve completed and blocked constraints" {
    var schema = try parseSchema(testing.allocator,
        \\{"anyOf":[{"type":"object","additionalProperties":false,"required":["outcome","work_product"],"properties":{"outcome":{"enum":["blocked","failed","needs_decision"]},"work_product":{"type":"object","additionalProperties":false,"properties":{"architecture":{"type":"string"},"tasks":{"type":"array","minItems":1,"items":{"type":"string"}}}}}},{"type":"object","additionalProperties":false,"required":["outcome","work_product"],"properties":{"outcome":{"const":"completed"},"work_product":{"type":"object","additionalProperties":false,"required":["architecture","tasks"],"properties":{"architecture":{"type":"string"},"tasks":{"type":"array","minItems":1,"items":{"type":"string"}}}}}}]}
    );
    defer schema.deinit();
    const Case = struct { text: []const u8, valid: bool };
    for ([_]Case{
        .{ .text = "{\"outcome\":\"completed\",\"work_product\":{\"architecture\":\"done\",\"tasks\":[\"implement\"]}}", .valid = true },
        .{ .text = "{\"work_product\":{\"tasks\":[\"implement\"],\"architecture\":\"done\"},\"outcome\":\"completed\"}", .valid = true },
        .{ .text = "{\"outcome\":\"blocked\",\"work_product\":{}}", .valid = true },
        .{ .text = "{\"work_product\":{},\"outcome\":\"blocked\"}", .valid = true },
        .{ .text = "{\"outcome\":\"completed\",\"work_product\":{\"architecture\":\"done\",\"tasks\":[]}}", .valid = false },
        .{ .text = "{\"outcome\":\"completed\",\"work_product\":{\"architecture\":\"done\"}}", .valid = false },
        .{ .text = "{\"work_product\":{},\"outcome\":\"completed\"}", .valid = false },
        .{ .text = "{\"outcome\":\"blocked\",\"work_product\":{\"tasks\":[]}}", .valid = false },
        .{ .text = "{\"outcome\":\"other\",\"work_product\":{}}", .valid = false },
        .{ .text = "{\"outcome\":\"blocked\",\"work_product\":\"{}\"}", .valid = false },
    }) |case| {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        var accepted = true;
        for (case.text) |byte| {
            if (!try g.acceptByte(byte)) {
                accepted = false;
                break;
            }
        }
        try testing.expectEqual(case.valid, accepted and g.isComplete());
    }
}

test "grammar overlapping union snapshots masks and repeated nested values" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"array","items":{"anyOf":[{"type":"object","additionalProperties":false,"required":["tag","value"],"properties":{"tag":{"const":"a"},"value":{"type":"string","minLength":1}}},{"type":"object","additionalProperties":false,"required":["tag","value"],"properties":{"tag":{"const":"b"},"value":{"type":"array","minItems":1,"items":{"enum":[1,2]}}}}]}}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "[{\"tag\":\"");
    const snap = try g.snapshot();
    defer g.discardSnapshot(snap);
    var mask = try g.allowedBytes();
    try testing.expect(mask.contains('a') and mask.contains('b'));
    try testing.expect(!mask.contains('c'));
    try feed(&g, "a\",\"value\":\"");
    mask = try g.allowedBytes();
    try testing.expect(!mask.contains('"'));
    try testing.expect(!try g.acceptByte('"'));
    try feed(&g, "text\"}");
    try testing.expectEqual(@as(usize, 1), g.live);
    try g.restoreFrom(snap);
    try feed(&g, "b\",\"value\":[");
    mask = try g.allowedBytes();
    try testing.expect(!mask.contains(']') and mask.contains('1'));
    try feed(&g, "1]}");
    for (0..64) |_| {
        try feed(&g, ",{\"value\":\"text\",\"tag\":\"a\"}");
        try testing.expectEqual(@as(usize, 1), g.live);
    }
    try feed(&g, "]");
    try testing.expect(g.isComplete());
}

test "grammar overlapping primitive alternatives and nested unions" {
    var schema = try parseSchema(testing.allocator,
        \\{"anyOf":[{"anyOf":[{"enum":["abc"]},{"enum":["abd"]}]},{"enum":["abe"]}]}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "\"ab");
    const mask = try g.allowedBytes();
    try testing.expect(mask.contains('c') and mask.contains('d') and mask.contains('e'));
    try testing.expect(!mask.contains('f'));
    try feed(&g, "d\"");
    try testing.expect(g.isComplete());
}

test "grammar accepts simple object matching schema" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try feed(&g, "{\"name\":\"alice\"}");
    try testing.expect(g.isComplete());
}

test "grammar rejects missing required" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    // Empty object is missing required `name`
    try testing.expectError(error.GrammarRejected, feed(&g, "{}"));
}

test "grammar rejects unknown property when additional=false" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"additionalProperties":false}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    // After typing "age" through the prefix-match phase, `e"` tries to close the key — but `age`
    // isn't a known property and additional is false, so it should reject when matching.
    // (Our grammar rejects sooner — when the second char doesn't extend `name`.)
    try testing.expectError(error.GrammarRejected, feed(&g, "{\"a"));
}

test "grammar enforces enum values" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"role":{"enum":["admin","user"]}},"required":["role"]}
    );
    defer schema.deinit();

    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, "{\"role\":\"admin\"}");
        try testing.expect(g.isComplete());
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "{\"role\":\"guest"));
    }
}

test "grammar accepts array of integers" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"array","items":{"type":"integer"}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try feed(&g, "[1, 2, 30, -7]");
    try testing.expect(g.isComplete());
}

test "grammar rejects float in integer array" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"array","items":{"type":"integer"}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try testing.expectError(error.GrammarRejected, feed(&g, "[1.5"));
}

test "grammar handles string escapes and unicode" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\"}");
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "\"hi\\n\\u00e9!\"");
    try testing.expect(g.isComplete());
}

test "grammar rejects unescaped control char in string" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\"}");
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try testing.expectError(error.GrammarRejected, feed(&g, "\"hi\nthere\""));
}

test "grammar respects minLength and maxLength" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"string","minLength":2,"maxLength":3}
    );
    defer schema.deinit();
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "\"a\""));
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, "\"abc\"");
        try testing.expect(g.isComplete());
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "\"abcd"));
    }
}

test "a string at maxLength admits its closing quote and no escape" {
    // A `\` at maxLength opens an escape no character can finish, so the mask
    // comes back empty. maxLength counts raw bytes and whole escapes, one each.
    const max3 =
        \\{"type":"string","maxLength":3}
    ;
    const exactly3 =
        \\{"type":"string","minLength":3,"maxLength":3}
    ;
    const cases = [_]struct { schema: []const u8, prefix: []const u8, byte: u8, ok: bool }{
        .{ .schema = max3, .prefix = "\"abc", .byte = '\\', .ok = false },
        .{ .schema = max3, .prefix = "\"abc", .byte = '"', .ok = true },
        .{ .schema = max3, .prefix = "\"ab\\u00e9", .byte = '\\', .ok = false },
        .{ .schema = max3, .prefix = "\"a\xc3\xa9", .byte = '\\', .ok = false },
        // One unit short, an escape still finishes.
        .{ .schema = max3, .prefix = "\"ab", .byte = '\\', .ok = true },
        .{ .schema = max3, .prefix = "\"ab\\", .byte = 'n', .ok = true },
        .{ .schema = max3, .prefix = "\"ab\\u00e", .byte = '9', .ok = true },
        .{ .schema = exactly3, .prefix = "\"ab", .byte = '"', .ok = false },
        .{ .schema = exactly3, .prefix = "\"ab\\n", .byte = '"', .ok = true },
    };
    for (cases) |c| {
        errdefer std.debug.print("prefix {s} byte {c}\n", .{ c.prefix, c.byte });
        var schema = try parseSchema(testing.allocator, c.schema);
        defer schema.deinit();
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, c.prefix);
        const mask = try g.allowedBytes();
        try testing.expectEqual(c.ok, mask.contains(c.byte));
    }
}

test "grammar respects minItems and maxItems" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":3}
    );
    defer schema.deinit();
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "[1]"));
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, "[1,2,3]");
        try testing.expect(g.isComplete());
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "[1,2,3,4"));
    }
}

test "grammar admits free whitespace inside the root value only" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    for (" \t\n\r") |ws| try testing.expect(!(try g.allowedBytes()).contains(ws));
    try testing.expect(!try g.acceptByte('\n'));
    try feed(&g, "{\n  \"x\" : 42\n}");
    try testing.expect(g.isComplete());
    for (" \t\n\r") |ws| try testing.expect(!(try g.allowedBytes()).contains(ws));
    try testing.expect(!try g.acceptByte(' '));
}

test "grammar bounded leading separator preserves schema and snapshots" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    const initial = try g.snapshot();
    defer g.discardSnapshot(initial);
    g.allowLeadingSeparator();
    try feed(&g, "\n\n");
    const snap = try g.snapshot();
    defer g.discardSnapshot(snap);
    var i: usize = 2;
    while (i < MAX_FREE_WS) : (i += 1) try testing.expect(try g.acceptByte('\n'));
    try testing.expect(!try g.acceptByte('\n'));
    const capped = try g.allowedBytes();
    try testing.expect(!capped.contains(' '));
    try testing.expect(capped.contains('{'));
    try feed(&g, "{\"x\":1}");
    try testing.expect(g.isComplete());
    try testing.expect(!try g.acceptByte(' '));

    try g.restoreFrom(snap);
    try feed(&g, "{\"x\":");
    try testing.expect(!try g.acceptByte('"'));
    try feed(&g, "1}");
    try testing.expect(g.isComplete());
    try g.restoreFrom(initial);
    try testing.expect(!try g.acceptByte('\n'));
}

test "grammar selects type-distinct union constraints" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"decision":{"type":["string","array"],"minLength":1,"minItems":1,"items":{"type":"string","minLength":1}}},"required":["decision"],"additionalProperties":false}
    );
    defer schema.deinit();
    for ([_][]const u8{ "{\"decision\":\"use existing service\"}", "{\"decision\":[\"first\",\"second\"]}" }) |valid| {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, valid);
        try testing.expect(g.isComplete());
    }
    for ([_][]const u8{ "{\"decision\":[\"first\",\"\"]}", "{\"decision\":\"\"}", "{\"decision\":[]}", "{\"decision\":42}" }) |invalid| {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, invalid));
    }
}

test "grammar selects nested oneOf and root anyOf by type" {
    for ([_][]const u8{
        \\{"oneOf":[{"type":"string","minLength":1},{"type":"object","properties":{"decision":{"anyOf":[{"type":"string","minLength":1},{"type":"array","minItems":1,"items":{"type":"string","minLength":1}}]}},"required":["decision"],"additionalProperties":false}]}
        ,
        \\{"anyOf":[{"type":"string","minLength":1},{"type":"object","properties":{"decision":{"anyOf":[{"type":"string","minLength":1},{"type":"array","minItems":1,"items":{"type":"string","minLength":1}}]}},"required":["decision"],"additionalProperties":false}]}
        ,
    }) |raw| {
        var schema = try parseSchema(testing.allocator, raw);
        defer schema.deinit();
        for ([_][]const u8{ "\"text\"", "{\"decision\":[\"text\"]}" }) |valid| {
            var g = try Grammar.init(testing.allocator, &schema);
            defer g.deinit();
            try feed(&g, valid);
            try testing.expect(g.isComplete());
        }
        for ([_][]const u8{ "\"\"", "{\"decision\":[\"text\",\"\"]}", "[]", "42" }) |invalid| {
            var g = try Grammar.init(testing.allocator, &schema);
            defer g.deinit();
            try testing.expectError(error.GrammarRejected, feed(&g, invalid));
        }
    }
}

test "allowedBytes initial returns object opener" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    const mask = try g.allowedBytes();
    try testing.expect(mask.contains('{'));
    try testing.expect(!mask.contains('['));
    try testing.expect(!mask.contains('"'));
}

test "allowedBytes after { restricts to property prefixes" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"additionalProperties":false}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    _ = try g.acceptByte('{');
    _ = try g.acceptByte('"');
    const mask = try g.allowedBytes();
    try testing.expect(mask.contains('n')); // start of "name"
    try testing.expect(mask.contains('a')); // start of "age"
    try testing.expect(!mask.contains('z'));
}

test "no comma after the last property when additionalProperties is false" {
    // The mask is the only thing standing between the model and off-schema
    // output, so a state it can enter must always have a legal next byte. With
    // every declared property seen and `additionalProperties:false`, a comma
    // leads to expect_key where NOTHING is legal — the mask comes back empty,
    // argmax over an all-(-inf) row picks id 0, and the resulting byte kills
    // the grammar (live: `"!__employee_id__"` spliced into an
    // otherwise conforming object once enforcement switched off).
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    for ("{\"name\":\"a\",\"age\":1") |b| try testing.expect(try g.acceptByte(b));

    const mask = try g.allowedBytes();
    try testing.expect(mask.contains('}'));
    try testing.expect(!mask.contains(','));
    try testing.expect(!try g.acceptByte(','));
}

test "comma still allowed while a property remains unseen" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    for ("{\"name\":\"a\"") |b| try testing.expect(try g.acceptByte(b));

    const mask = try g.allowedBytes();
    try testing.expect(mask.contains(','));
    // `}` is not: `age` is required and still unseen.
    try testing.expect(!mask.contains('}'));
}

test "an array at maxItems admits `]` and no comma" {
    // A comma at maxItems leads where no item is legal: free whitespace runs
    // out after MAX_FREE_WS and the mask comes back empty.
    const tags =
        \\{"type":"object","properties":{"tags":{"type":"array","items":{"type":"string"},"maxItems":3}}}
    ;
    const pair =
        \\{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":2}
    ;
    const nested =
        \\{"type":"array","items":{"type":"array","items":{"type":"integer"},"maxItems":1},"maxItems":2}
    ;
    const cases = [_]struct { schema: []const u8, prefix: []const u8, comma: bool, close: bool }{
        .{ .schema = tags, .prefix = "{\"tags\":[\"a\",\"b\"", .comma = true, .close = true },
        .{ .schema = tags, .prefix = "{\"tags\":[\"a\",\"b\",\"c\"", .comma = false, .close = true },
        .{ .schema = pair, .prefix = "[1", .comma = true, .close = false },
        .{ .schema = pair, .prefix = "[1,2", .comma = false, .close = true },
        .{ .schema = nested, .prefix = "[[1", .comma = false, .close = true },
        .{ .schema = nested, .prefix = "[[1]", .comma = true, .close = true },
        .{ .schema = nested, .prefix = "[[1],[2]", .comma = false, .close = true },
    };
    for (cases) |c| {
        errdefer std.debug.print("prefix {s}\n", .{c.prefix});
        var schema = try parseSchema(testing.allocator, c.schema);
        defer schema.deinit();
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, c.prefix);
        const mask = try g.allowedBytes();
        try testing.expectEqual(c.comma, mask.contains(','));
        try testing.expectEqual(c.close, mask.contains(']'));
    }
}

test "snapshot/restore roundtrip" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    _ = try g.acceptByte('{');
    const snap = try g.snapshot();
    defer g.discardSnapshot(snap);

    _ = try g.acceptByte('"');
    _ = try g.acceptByte('a');
    _ = try g.acceptByte('"');
    try g.restoreFrom(snap);

    // After restore we're back at expect_first_key_or_close. `"` is allowed
    // (start the required key); `}` is NOT allowed because required `a` is unseen.
    const mask = try g.allowedBytes();
    try testing.expect(mask.contains('"'));
    try testing.expect(!mask.contains('}'));
}

test "cruise-app-style nested schema parses sample response" {
    const src =
        \\{
        \\  "type":"object",
        \\  "properties":{
        \\    "blocks":{
        \\      "type":"array",
        \\      "items":{
        \\        "anyOf":[
        \\          {"type":"object","properties":{"type":{"enum":["text"]},"content":{"type":"string"}},"required":["type","content"],"additionalProperties":false}
        \\        ]
        \\      }
        \\    }
        \\  },
        \\  "required":["blocks"],
        \\  "additionalProperties":false
        \\}
    ;
    var schema = try parseSchema(testing.allocator, src);
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try feed(&g, "{\"blocks\":[{\"type\":\"text\",\"content\":\"hi\"}]}");
    try testing.expect(g.isComplete());
}

// A masked model whose real argmax is off-schema falls back to whitespace,
// which the grammar admitted forever; the bar is that a free-whitespace run
// ends and structure is forced.
test "free whitespace is capped so a masked model cannot idle forever" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try testing.expect(try g.acceptByte('{'));
    var i: usize = 0;
    while (i < MAX_FREE_WS) : (i += 1) try testing.expect(try g.acceptByte('\n'));
    try testing.expect(!try g.acceptByte('\n'));
    const capped = try g.allowedBytes();
    try testing.expect(!capped.contains(' '));
    try testing.expect(capped.contains('"'));

    // A snapshot carries the run; a structural byte resets it.
    const snap = try g.snapshot();
    defer g.discardSnapshot(snap);
    try feed(&g, "\"x\":");
    try testing.expect(try g.acceptByte(' '));
    try g.restoreFrom(snap);
    try testing.expect(!try g.acceptByte(' '));

    try feed(&g, "\"x\":1}");
    try testing.expect(g.isComplete());
}

test "grammar enforces a $ref into $defs like the inlined schema" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","additionalProperties":false,"required":["facts"],
        \\ "properties":{"facts":{"type":"array","items":{"$ref":"#/$defs/Fact"}}},
        \\ "$defs":{"Fact":{"type":"object","additionalProperties":false,"required":["kind"],
        \\   "properties":{"kind":{"enum":["fact"]}}}}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"facts\":[{\"kind\":\"fact\"}]}");
    try testing.expect(g.isComplete());

    var bad = try Grammar.init(testing.allocator, &schema);
    defer bad.deinit();
    try testing.expectError(error.GrammarRejected, feed(&bad, "{\"facts\":[false"));
}

test "grammar enforces a recursive $ref at every depth" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","additionalProperties":false,"required":["name"],
        \\ "properties":{"name":{"type":"string"},"children":{"type":"array","items":{"$ref":"#"}}}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"name\":\"a\",\"children\":[{\"name\":\"b\",\"children\":[{\"name\":\"c\"}]}]}");
    try testing.expect(g.isComplete());

    var bad = try Grammar.init(testing.allocator, &schema);
    defer bad.deinit();
    try testing.expectError(error.GrammarRejected, feed(&bad, "{\"name\":\"a\",\"children\":[{\"x"));
}

test "a value whose schema names no type accepts any object" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","required":["meta"],"properties":{"meta":{"description":"free-form"}}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"meta\":{\"k\":[1,{\"x\":null}]}}");
    try testing.expect(g.isComplete());
}

test "object cardinality limits tool calls to exactly one entry" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"calls":{"type":"array","items":{"type":"object","properties":{"list_files":{"type":"object"},"read_file":{"type":"object"}},"minProperties":1,"maxProperties":1,"additionalProperties":false}}},"required":["calls"]}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"calls\":[{");
    try testing.expect(!(try g.allowedBytes()).contains('}'));
    try feed(&g, "\"list_files\":{}");
    const mask = try g.allowedBytes();
    try testing.expect(mask.contains('}'));
    try testing.expect(!mask.contains(','));
    try testing.expect(!try g.acceptByte(','));
    try feed(&g, "}]}");
    try testing.expect(g.isComplete());
}

test "object cardinality counts additional keys and survives snapshots" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","additionalProperties":true,"minProperties":2,"maxProperties":2}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"first\":[]");
    const snap = try g.snapshot();
    defer g.discardSnapshot(snap);
    try testing.expect(!(try g.allowedBytes()).contains('}'));
    try feed(&g, ",\"second\":{}");
    try testing.expect(!(try g.allowedBytes()).contains(','));
    try g.restoreFrom(snap);
    try testing.expect((try g.allowedBytes()).contains(','));
    try testing.expect(!(try g.allowedBytes()).contains('}'));
    try feed(&g, ",\"third\":true}");
    try testing.expect(g.isComplete());
}

test "object cardinality reserves capacity for required properties" {
    inline for (.{ false, true }) |additional| {
        const src = if (additional)
            \\{"type":"object","properties":{"optional":{"type":"boolean"},"required":{"type":"boolean"}},"required":["required"],"maxProperties":1,"additionalProperties":true}
        else
            \\{"type":"object","properties":{"optional":{"type":"boolean"},"required":{"type":"boolean"}},"required":["required"],"maxProperties":1,"additionalProperties":false}
        ;
        var schema = try parseSchema(testing.allocator, src);
        defer schema.deinit();
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, "{\"");
        const mask = try g.allowedBytes();
        try testing.expect(mask.contains('r'));
        try testing.expect(!mask.contains('o'));
        try testing.expect(!mask.contains('x'));
        try feed(&g, "required\":true}");
        try testing.expect(g.isComplete());
    }
}

test "object cardinality zero maximum permits only empty object" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"x":{"type":"integer"}},"additionalProperties":true,"maxProperties":0}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{");
    try testing.expect(!(try g.allowedBytes()).contains('"'));
    try feed(&g, "}");
    try testing.expect(g.isComplete());
}

test "bounded string cannot start an escape after its length cap" {
    for ([_]u32{ 0, 1, 512 }) |max| {
        const raw = try std.fmt.allocPrint(testing.allocator, "{{\"type\":\"string\",\"maxLength\":{d}}}", .{max});
        defer testing.allocator.free(raw);
        var schema = try parseSchema(testing.allocator, raw);
        defer schema.deinit();
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, "\"");
        for (0..max) |_| try feed(&g, "a");
        try testing.expect(!(try g.allowedBytes()).contains('\\'));
        try testing.expect(!try g.acceptByte('\\'));
        try feed(&g, "\"");
        try testing.expect(g.isComplete());
    }
    for ([_][]const u8{ "\"a\\n\"", "\"a\\u0062\"" }) |text| {
        var schema = try parseSchema(testing.allocator, "{\"type\":\"string\",\"maxLength\":2}");
        defer schema.deinit();
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, text);
        try testing.expect(g.isComplete());
    }
}

test "bounded array cannot promise another item after its item cap" {
    for ([_]u32{ 0, 1, 32 }) |max| {
        const raw = try std.fmt.allocPrint(testing.allocator, "{{\"type\":\"array\",\"maxItems\":{d},\"items\":{{\"type\":\"boolean\"}}}}", .{max});
        defer testing.allocator.free(raw);
        var schema = try parseSchema(testing.allocator, raw);
        defer schema.deinit();
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, "[");
        for (0..max) |i| {
            if (i != 0) try feed(&g, ",");
            try feed(&g, "true");
        }
        try testing.expect(!(try g.allowedBytes()).contains(','));
        try testing.expect(!try g.acceptByte(','));
        try feed(&g, "]");
        try testing.expect(g.isComplete());
    }
}

test "closed empty object cannot open a key with no legal continuation" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","additionalProperties":false}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{");
    try testing.expect(!(try g.allowedBytes()).contains('"'));
    try feed(&g, "}");
    try testing.expect(g.isComplete());
}

test "referenced union branches retain object bounds and child constraints" {
    var schema = try parseSchema(testing.allocator,
        \\{"$ref":"#/$defs/Choice","$defs":{"Choice":{"anyOf":[{"type":"object","properties":{"name":{"type":"string","minLength":1}},"required":["name"],"minProperties":1,"maxProperties":1,"additionalProperties":false},{"type":"object","properties":{"items":{"type":"array","minItems":1,"items":{"type":"string","minLength":1}}},"required":["items"],"minProperties":1,"maxProperties":1,"additionalProperties":false}]}}}
    );
    defer schema.deinit();
    for ([_][]const u8{ "{\"name\":\"one\"}", "{\"items\":[\"one\"]}" }) |value| {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, value);
        try testing.expect(g.isComplete());
    }
    for ([_][]const u8{ "{}", "{\"name\":\"\"}", "{\"items\":[]}", "{\"name\":\"one\",\"items\":[\"one\"]}" }) |value| {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, value));
    }
}

test "recursive union reference with a terminal branch remains usable" {
    var schema = try parseSchema(testing.allocator,
        \\{"$defs":{"node":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"string","minLength":1}]}},"$ref":"#/$defs/node"}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    const snap = try g.snapshot();
    defer g.discardSnapshot(snap);
    try testing.expect((try g.allowedBytes()).contains('"'));
    try feed(&g, "\"text\"");
    try testing.expect(g.isComplete());
    try g.restoreFrom(snap);
    try feed(&g, "\"again\"");
    try testing.expect(g.isComplete());
}

test "nonproductive recursive union rejects without unbounded branch lookup" {
    var schema = try parseSchema(testing.allocator,
        \\{"$defs":{"node":{"anyOf":[{"$ref":"#/$defs/node"}]}},"$ref":"#/$defs/node"}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try testing.expect(!(try g.allowedBytes()).contains('"'));
    try testing.expect(!try g.acceptByte('"'));
}

test "branching recursive union preserves a terminal branch and rejects other types" {
    var schema = try parseSchema(testing.allocator,
        \\{"$defs":{"node":{"anyOf":[{"$ref":"#/$defs/node"},{"$ref":"#/$defs/node"},{"type":"string","minLength":1}]}},"$ref":"#/$defs/node"}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try testing.expect((try g.allowedBytes()).contains('"'));
    try testing.expect(!try g.acceptByte('{'));
    // A cyclic alternative must not hide a viable terminal branch.
    try feed(&g, "\"text\"");
    try testing.expect(g.isComplete());
}

test "recursive union keeps terminal child constraints after cycle pruning" {
    var schema = try parseSchema(testing.allocator,
        \\{"$defs":{"node":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"string","minLength":1}]}},"$ref":"#/$defs/node"}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "\"");
    try testing.expect(!(try g.allowedBytes()).contains('"'));
    try testing.expect(!try g.acceptByte('"'));
    try feed(&g, "text\"");
    try testing.expect(g.isComplete());
}
