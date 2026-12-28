//! continuation, joined text, cache key, echoModelName

const rp_mod = @import("../../sdk/grammar/protocol.zig");
const maxRequestBytesFor = @import("../http/router.zig").maxRequestBytesFor;
const splitConstrainedResponse = @import("chat_completions.zig").splitConstrainedResponse;
const formatChatUsage = @import("format.zig").formatChatUsage;
const request_mod = @import("../../sdk/request/request.zig");
const std = @import("std");
const chat_mod = @import("../chat/chat.zig");
const testing = std.testing;

/// `continue_final_message`: extend the trailing assistant message instead of
/// answering after it. vLLM's spelling, because a client that already knows how
/// to ask another local server for this should not have to learn a second name.
///
/// The flag alone is not enough — the conversation has to BE continuable
/// (`chat_mod.continuationRequested`). A flag set on a user-final request is
/// ignored rather than 400'd: the request is perfectly answerable as an
/// ordinary turn, and refusing it would break the obvious client that sets the
/// field once for the whole session.
pub fn continueFinalMessageRequested(root: std.json.ObjectMap, messages: []const chat_mod.Message) bool {
    const v = root.get("continue_final_message") orelse return false;
    if (v != .bool or !v.bool) return false;
    return chat_mod.continuationRequested(messages);
}

/// Why this model cannot serve a continuation, or null when it can.
///
/// An engine that owns its template (`Caps.owns_template`) renders through it
/// inside the engine and is unreachable from this process — there is nowhere to append
/// the partial reply, so a continuation there would silently render it as
/// history and open a second assistant turn.
///
/// ONE predicate, consulted by BOTH surfaces before they render, so a model
/// that cannot serve one is never handed to `cachedFormatChat`'s backstop —
/// which returns an error no handler can turn into a response, and therefore
/// hangs up the socket with no status line at all. What the two surfaces do
/// with the answer differs, and must: the OpenAI surface was ASKED and gets a
/// named 400, while `/v1/messages` infers the request from the message list and
/// falls back to an ordinary turn — refusing a request the client never made
/// would break every Anthropic SDK caller on an embedded-engine model.
pub fn continuationRejectReason(embedded_engine: bool) ?[]const u8 {
    if (embedded_engine) {
        return "continue_final_message is not supported by this model: its chat " ++
            "template is rendered inside the embedded GGUF engine, so there is " ++
            "nowhere to append the partial reply. Send the partial text as the " ++
            "end of your prompt instead.";
    }
    return null;
}

pub fn schemaContinuationRequested(root: std.json.ObjectMap) bool {
    const flag = root.get("continue_final_message") orelse return false;
    if (flag != .bool or !flag.bool) return false;
    const rf = root.get("response_format") orelse return false;
    if (rf != .object) return false;
    const kind = rf.object.get("type") orelse return false;
    return kind == .string and std.mem.eql(u8, kind.string, "json_schema");
}

/// Validate the wire's last message before history filtering can drop it.
pub fn schemaContinuationPrefix(root: std.json.ObjectMap) ?[]const u8 {
    const messages = root.get("messages") orelse return null;
    if (messages != .array or messages.array.items.len == 0) return null;
    const last = messages.array.items[messages.array.items.len - 1];
    if (last != .object) return null;
    const role = last.object.get("role") orelse return null;
    if (role != .string or !std.mem.eql(u8, role.string, "assistant")) return null;
    const content = last.object.get("content") orelse return null;
    if (content != .string or content.string.len == 0) return null;
    if (last.object.get("tool_calls")) |calls| {
        if (calls != .null and (calls != .array or calls.array.items.len != 0)) return null;
    }
    return content.string;
}

pub fn schemaContinuationRejectReason(has_tools: bool, thinking: bool, mlx_engine: bool, stops: usize) ?[]const u8 {
    if (has_tools) return "JSON schema continuation cannot be combined with tools; its token mask must remain active";
    if (thinking) return "JSON schema continuation requires thinking disabled: the prefix must already be in the JSON body, not before the reasoning boundary";
    if (!mlx_engine) return "JSON schema continuation requires the MLX grammar-constrained engine";
    if (stops != 0) return "JSON schema continuation cannot use custom stop strings that could cut an incomplete value";
    return null;
}

pub fn schemaContinuationFinishReason(sampling: request_mod.SamplingParams, reason: []const u8) ![]const u8 {
    const c = sampling.constraint orelse return reason;
    if (!c.primed) return reason;
    if (c.primedComplete() and (std.mem.eql(u8, reason, "stop") or std.mem.eql(u8, reason, "length"))) return "stop";
    if (std.mem.eql(u8, reason, "stop")) return error.InvalidGrammarToken;
    return reason;
}

pub fn schemaContinuationTrimStart(sampling: request_mod.SamplingParams, start: ?usize) ?usize {
    // Grammar state describes all emitted bytes; trimming would invalidate it.
    if (sampling.constraint) |c| if (c.primed) return null;
    return start;
}

const JoinedText = struct { text: []const u8, owned: bool };

/// Collect every `{"type":"text"}` part of a content array into one string,
/// in order, '\n'-joined. A single (or no) text part borrows the JSON's
/// bytes (`owned=false`); 2+ parts allocate (`owned=true`, caller frees).
///
/// Multiple text parts are real traffic: opencode plan mode appends its
/// "Plan Mode - System Reminder" as a SECOND text part on the user message,
/// and last-wins here dropped the user's actual prompt — the model answered
/// "What would you like to accomplish?" to every first plan-mode message
/// (issue #195).
pub fn joinedTextParts(allocator: std.mem.Allocator, parts: []const std.json.Value) !JoinedText {
    var single: []const u8 = "";
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);
    var n: usize = 0;
    for (parts) |part| {
        if (part != .object) continue;
        const ptype = part.object.get("type") orelse continue;
        if (ptype != .string or !std.mem.eql(u8, ptype.string, "text")) continue;
        const tv = part.object.get("text") orelse continue;
        if (tv != .string or tv.string.len == 0) continue;
        n += 1;
        if (n == 1) {
            single = tv.string;
            continue;
        }
        if (n == 2) try buf.appendSlice(allocator, single);
        try buf.append(allocator, '\n');
        try buf.appendSlice(allocator, tv.string);
    }
    if (n <= 1) return .{ .text = single, .owned = false };
    return .{ .text = try buf.toOwnedSlice(allocator), .owned = true };
}

/// Workload key for hot-cache eviction (#378): `prompt_cache_key` (OpenAI's own
/// routing field) > `metadata.user_id` (Anthropic; Claude Code sends its session
/// id) > the system prompt (OpenAI `messages[0]`, Anthropic `system`, Responses
/// `instructions`) > 0 = anonymous. Text parts hash in order like `joinedTextParts`.
pub fn requestCacheKey(root: std.json.ObjectMap) u64 {
    if (root.get("prompt_cache_key")) |v| if (v == .string and v.string.len > 0)
        return std.hash.Wyhash.hash(1, v.string);
    if (root.get("metadata")) |mv| if (mv == .object) {
        if (mv.object.get("user_id")) |v| if (v == .string and v.string.len > 0)
            return std.hash.Wyhash.hash(2, v.string);
    };
    if (root.get("messages")) |mv| if (mv == .array and mv.array.items.len > 0) {
        const first = mv.array.items[0];
        if (first == .object) if (first.object.get("role")) |r| if (r == .string and std.mem.eql(u8, chat_mod.canonicalRole(r.string), "system")) {
            if (first.object.get("content")) |c| return hashTextValue(c) orelse 0;
        };
    };
    if (root.get("system")) |v| return hashTextValue(v) orelse 0;
    if (root.get("instructions")) |v| return hashTextValue(v) orelse 0;
    return 0;
}

fn hashTextValue(v: std.json.Value) ?u64 {
    var h = std.hash.Wyhash.init(3);
    var n: usize = 0;
    switch (v) {
        .string => |t| {
            if (t.len == 0) return null;
            h.update(t);
            n = 1;
        },
        .array => |parts| for (parts.items) |part| {
            if (part != .object) continue;
            const ptype = part.object.get("type") orelse continue;
            if (ptype != .string or !std.mem.eql(u8, ptype.string, "text")) continue;
            const tv = part.object.get("text") orelse continue;
            if (tv != .string or tv.string.len == 0) continue;
            if (n > 0) h.update("\n");
            h.update(tv.string);
            n += 1;
        },
        else => {},
    }
    return if (n == 0) null else h.final();
}

/// The `model` a response echoes: the client's own string, as SDKs expect, unless it cannot
/// sit verbatim inside a JSON string (the response templates splice it unescaped).
pub fn echoModelName(root: std.json.ObjectMap, fallback: []const u8) []const u8 {
    const v = root.get("model") orelse return fallback;
    if (v != .string or !std.unicode.utf8ValidateSlice(v.string)) return fallback;
    for (v.string) |c| if (c < 0x20 or c == '"' or c == '\\') return fallback;
    return v.string;
}

// ── tests ──

test "continuationRejectReason names the embedded engine, and only it" {
    // An MLX checkpoint renders through our own Jinja, so the prefill has
    // somewhere to go.
    try std.testing.expect(continuationRejectReason(false) == null);
    // An engine-owned template does not, and the refusal has to SAY so — the reason is what a
    // client reads instead of the answer it asked for.
    const reason = continuationRejectReason(true) orelse return error.NoReason;
    try std.testing.expect(std.mem.indexOf(u8, reason, "continue_final_message") != null);
    try std.testing.expect(std.mem.indexOf(u8, reason, "embedded GGUF engine") != null);
}

test "content-array text parts JOIN in order — plan-mode's [prompt, reminder] shape (issue #195)" {
    // opencode plan mode appends its system-reminder as a SECOND text part on
    // the user message. Last-wins parsing kept only the reminder, so the model
    // saw no user prompt at all.
    const body =
        \\[{"type":"text","text":"analyze project"},
        \\ {"type":"image_url","image_url":{"url":"data:x"}},
        \\ {"type":"text","text":"<system-reminder>plan mode</system-reminder>"}]
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const j = try joinedTextParts(testing.allocator, parsed.value.array.items);
    defer if (j.owned) testing.allocator.free(j.text);
    try testing.expect(j.owned);
    try testing.expectEqualStrings("analyze project\n<system-reminder>plan mode</system-reminder>", j.text);
}

test "joinedTextParts: single text part borrows; empty and non-text parts ignored" {
    const body =
        \\[{"type":"text","text":""}, {"type":"input_audio"}, {"type":"text","text":"hello"}, {"nope":1}]
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const j = try joinedTextParts(testing.allocator, parsed.value.array.items);
    try testing.expect(!j.owned);
    try testing.expectEqualStrings("hello", j.text);

    const none = try joinedTextParts(testing.allocator, &.{});
    try testing.expect(!none.owned);
    try testing.expectEqualStrings("", none.text);
}

fn cacheKeyOf(body: []const u8) !u64 {
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    return requestCacheKey(parsed.value.object);
}

test "canonicalRole: developer is the system turn; every other role is itself" {
    try testing.expectEqualStrings("system", chat_mod.canonicalRole("developer"));
    try testing.expectEqualStrings("system", chat_mod.canonicalRole("system"));
    try testing.expectEqualStrings("tool", chat_mod.canonicalRole("tool"));
    try testing.expectEqualStrings("assistant", chat_mod.canonicalRole("assistant"));
}

test "requestCacheKey: prompt_cache_key > metadata.user_id > system prompt > anonymous" {
    const sys_str = try cacheKeyOf(
        \\{"messages":[{"role":"system","content":"You are S."},{"role":"user","content":"hi"}]}
    );
    const sys_parts = try cacheKeyOf(
        \\{"messages":[{"role":"system","content":[{"type":"text","text":"You are S."}]}]}
    );
    const anth = try cacheKeyOf(
        \\{"system":[{"type":"text","text":"You are S."}],"messages":[{"role":"user","content":"hi"}]}
    );
    const resp = try cacheKeyOf(
        \\{"instructions":"You are S.","input":"hi"}
    );
    try testing.expect(sys_str != 0);
    try testing.expectEqual(sys_str, sys_parts);
    try testing.expectEqual(sys_str, anth);
    try testing.expectEqual(sys_str, resp);
    // OpenAI's reasoning-model spelling of the system turn (pi sends it).
    try testing.expectEqual(sys_str, try cacheKeyOf(
        \\{"messages":[{"role":"developer","content":"You are S."},{"role":"user","content":"hi"}]}
    ));
    try testing.expect(sys_str != try cacheKeyOf(
        \\{"messages":[{"role":"system","content":"You are T."}]}
    ));

    const uid = try cacheKeyOf(
        \\{"metadata":{"user_id":"sess-1"},"messages":[{"role":"system","content":"You are S."}]}
    );
    try testing.expect(uid != 0 and uid != sys_str);
    const pck = try cacheKeyOf(
        \\{"prompt_cache_key":"batch","metadata":{"user_id":"sess-1"},"messages":[{"role":"system","content":"You are S."}]}
    );
    try testing.expect(pck != 0 and pck != uid);
    try testing.expectEqual(pck, try cacheKeyOf(
        \\{"prompt_cache_key":"batch","prompt":"doc"}
    ));

    try testing.expectEqual(@as(u64, 0), try cacheKeyOf(
        \\{"messages":[{"role":"user","content":"hi"}]}
    ));
    try testing.expectEqual(@as(u64, 0), try cacheKeyOf(
        \\{"prompt_cache_key":"","prompt":"doc"}
    ));
}

test "echoModelName: a client model name the templates cannot splice falls back to the model type" {
    const allocator = std.testing.allocator;
    const cases = [_]struct { body: []const u8, want: []const u8 }{
        .{ .body = "{\"model\":\"gpt-4\"}", .want = "gpt-4" },
        .{ .body = "{\"model\":\"org\\/repo\"}", .want = "org/repo" },
        .{ .body = "{\"model\":\"漢字\"}", .want = "漢字" },
        .{ .body = "{}", .want = "qwen3" },
        .{ .body = "{\"model\":5}", .want = "qwen3" },
        .{ .body = "{\"model\":\"a\\u0000b\"}", .want = "qwen3" },
        .{ .body = "{\"model\":\"a\\\"b\"}", .want = "qwen3" },
        .{ .body = "{\"model\":\"a\\\\b\"}", .want = "qwen3" },
    };
    for (cases) |case| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, case.body, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings(case.want, echoModelName(parsed.value.object, "qwen3"));
    }
}

test "schema priming admission rejects tools reasoning unsupported engines and custom stops" {
    try std.testing.expect(schemaContinuationRejectReason(true, false, true, 0) != null);
    try std.testing.expect(schemaContinuationRejectReason(false, true, true, 0) != null);
    try std.testing.expect(schemaContinuationRejectReason(false, false, false, 0) != null);
    try std.testing.expect(schemaContinuationRejectReason(false, false, true, 1) != null);
    try std.testing.expectEqual(@as(?[]const u8, null), schemaContinuationRejectReason(false, false, true, 0));
}

test "schema priming request cap admits a one MiB partial JSON and its envelope" {
    try std.testing.expect(maxRequestBytesFor("/v1/chat/completions") >= 2 * 1024 * 1024);
}

test "schema priming wire requires the explicit continuation flag" {
    const a = std.testing.allocator;
    for ([_][]const u8{
        \\{"continue_final_message":true,"response_format":{"type":"json_schema"}}
        ,
        \\{"response_format":{"type":"json_schema"}}
        ,
        \\{"continue_final_message":false,"response_format":{"type":"json_schema"}}
        ,
        \\{"continue_final_message":true,"response_format":{"type":"text"}}
        ,
    }, 0..) |body, i| {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        try std.testing.expectEqual(i == 0, schemaContinuationRequested(parsed.value.object));
    }
}

test "schema priming uses only the raw final assistant text without filtering history" {
    const a = std.testing.allocator;
    for ([_][]const u8{
        \\{"messages":[{"role":"assistant","content":"{"}]}
        ,
        \\{"messages":[{"role":"assistant","content":"{"},{"role":"assistant","content":""}]}
        ,
        \\{"messages":[{"role":"assistant","content":"{"},{"role":"user","content":""}]}
        ,
        \\{"messages":[{"role":"assistant","content":[{"type":"text","text":"{"}]}]}
        ,
        \\{"messages":[{"role":"assistant","content":"{","tool_calls":[{}]}]}
        ,
    }, 0..) |body, i| {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const prefix = schemaContinuationPrefix(parsed.value.object);
        if (i == 0) try std.testing.expectEqualStrings("{", prefix.?) else try std.testing.expect(prefix == null);
    }
}

test "schema priming incomplete stops fail closed and repeated caps remain length" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"object\"}", .{});
    defer parsed.deinit();
    const tm = @import("../../sdk/grammar/token_mask.zig");
    const arena = std.heap.ArenaAllocator.init(a);
    var tb = try tm.TokenBytes.init(arena, &.{null}, 0);
    defer tb.deinit();
    var sc: request_mod.SchemaConstraint = undefined;
    try sc.initFromValue(a, parsed.value, &tb);
    defer sc.deinit();
    try sc.prime("{");
    const sampling = request_mod.SamplingParams{ .constraint = &sc.constraint };
    try std.testing.expectEqualStrings("length", try schemaContinuationFinishReason(sampling, "length"));
    try std.testing.expectError(error.InvalidGrammarToken, schemaContinuationFinishReason(sampling, "stop"));
    try sc.prime("}");
    try std.testing.expectEqualStrings("stop", try schemaContinuationFinishReason(sampling, "length"));
    try std.testing.expectEqualStrings("client_disconnect", try schemaContinuationFinishReason(sampling, "client_disconnect"));
}

test "schema priming streaming and non-streaming delivery emit only the exact suffix" {
    const a = std.testing.allocator;
    const p = rp_mod.Protocol.jsonOnly();
    const suffix = " <think>literal</think>\"}";
    var streaming = rp_mod.Delivery.init(&p);
    defer streaming.deinit(a);
    streaming.payload_byte = 0;
    streaming.content_started = true;
    var chunks = std.ArrayList(u8).empty;
    defer chunks.deinit(a);
    for (suffix) |b| {
        try streaming.feed(a, &.{b});
        try chunks.appendSlice(a, streaming.content.items);
    }
    streaming.clearOutput();
    try streaming.finish(a);
    try chunks.appendSlice(a, streaming.content.items);
    var routed: ?rp_mod.Delivery = null;
    defer if (routed) |*d| d.deinit(a);
    var constraint: request_mod.Constraint = undefined;
    constraint.proto = &p;
    constraint.primed = true;
    const split = try splitConstrainedResponse(a, &routed, .{ .constraint = &constraint }, suffix, 0, true, false);
    try std.testing.expectEqualStrings(suffix, split.content);
    try std.testing.expectEqualStrings(suffix, chunks.items);
    const usage = try formatChatUsage(a, 100, 7, 0, "");
    defer a.free(usage);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, usage, .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(i64, 7), parsed.value.object.get("completion_tokens").?.integer);
}

test "schema priming never trims bytes already accepted by its grammar" {
    var c: request_mod.Constraint = undefined;
    c.primed = true;
    try std.testing.expectEqual(@as(?usize, null), schemaContinuationTrimStart(.{ .constraint = &c }, 3));
    c.primed = false;
    try std.testing.expectEqual(@as(?usize, 3), schemaContinuationTrimStart(.{ .constraint = &c }, 3));
    try std.testing.expectEqual(@as(?usize, 3), schemaContinuationTrimStart(.{}, 3));
}
