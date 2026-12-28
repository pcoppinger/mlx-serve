//! Opt-in request/slot phase records; no prompt, headers, or response bytes.
const std = @import("std");
const log = @import("log.zig");

pub const Phase = enum {
    request_received,
    slot_admitted,
    disconnect_detected,
    cancellation_signalled,
    prefill_started,
    prefill_finished,
    prefill_cancel_observed,
    cache_restore_started,
    cache_restore_finished,
    prefill_reserve_started,
    prefill_reserve_finished,
    chunk_started,
    chunk_forward_built,
    chunk_eval_finished,
    chunk_cache_clear_finished,
    chunk_finished,
    salvage_started,
    salvage_finished,
    terminal_record_attempted,
    terminal_accounted,
    post_terminal_cache_started,
    post_terminal_cache_finished,
    completion_requested,
    pass_drain_started,
    pass_drain_finished,
    cleanup_queued,
    cleanup_started,
    cleanup_finished,
};
pub const Body = enum { http, websocket };
pub const Surface = enum { other, chat, completion, messages, responses, token_count, ollama };
pub fn surfaceFor(path: []const u8) Surface {
    const routes = .{ .{ "/v1/chat/completions", Surface.chat }, .{ "/v1/completions", Surface.completion }, .{ "/v1/messages", Surface.messages }, .{ "/v1/responses", Surface.responses }, .{ "/v1/chat/token-count", Surface.token_count }, .{ "/api/chat", Surface.ollama }, .{ "/api/generate", Surface.ollama } };
    inline for (routes) |route| if (std.mem.eql(u8, path, route[0])) return route[1];
    return .other;
}
pub const ids_shared = @import("shared.zig").Shared(std.atomic.Value(u64), "request_phase_ids", .init(1), @This());

pub fn enabled() bool {
    return @import("../../env.zig").one(.MLX_SERVE_REQUEST_PHASE_TRACE);
}

// Immutable copies outlive the connection and slot. No trace state is shared
// between connection and inference threads, and disabled tracing reads no clock.
pub const Trace = struct {
    id: u64 = 0,
    slot: u64 = 0,
    started_ns: i96 = 0,
    sha256: [32]u8 = @splat(0),
    body: Body = .http,
    surface: Surface = .other,

    pub fn begin(io: std.Io, on: bool, bytes: []const u8, body: Body) Trace {
        if (!on) return .{};
        var trace = Trace{
            .id = ids_shared.get().fetchAdd(1, .monotonic),
            .started_ns = std.Io.Timestamp.now(io, .boot).toNanoseconds(),
            .body = body,
        };
        std.crypto.hash.sha2.Sha256.hash(bytes, &trace.sha256, .{});
        return trace;
    }

    pub fn withSlot(self: Trace, id: u64) Trace {
        var copy = self;
        copy.slot = id;
        return copy;
    }
    pub fn withSurface(self: Trace, surface: Surface) Trace {
        var copy = self;
        copy.surface = surface;
        return copy;
    }

    pub fn formatAt(self: Trace, buf: []u8, now_ns: i96, phase: Phase, position: usize, width: usize) !?[]const u8 {
        if (self.id == 0) return null;
        const hash = std.fmt.bytesToHex(self.sha256, .lower);
        return try std.fmt.bufPrint(
            buf,
            "[request-phase] request={d} slot={d} body={s} surface={s} sha256={s} started_boot_ns={d} boot_ns={d} elapsed_ns={d} phase={s} position={d} width={d}\n",
            .{ self.id, self.slot, @tagName(self.body), @tagName(self.surface), hash, self.started_ns, now_ns, now_ns -| self.started_ns, @tagName(phase), position, width },
        );
    }

    pub fn emit(self: Trace, io: std.Io, phase: Phase, position: usize, width: usize) void {
        if (self.id == 0) return;
        var buf: [512]u8 = undefined;
        const line = self.formatAt(&buf, std.Io.Timestamp.now(io, .boot).toNanoseconds(), phase, position, width) catch unreachable;
        log.info("{s}", .{line.?});
    }
};

test "request phase trace disabled does not emit or mutate the output buffer" {
    var buf: [512]u8 = @splat(0xa5);
    const trace = Trace.begin(std.testing.io, false, "private body", .http);
    try std.testing.expectEqual(@as(u64, 0), trace.id);
    try std.testing.expectEqual(@as(?[]const u8, null), try trace.formatAt(&buf, 99, .cleanup_finished, 0, 0));
    for (buf) |byte| try std.testing.expectEqual(@as(u8, 0xa5), byte);
}

test "request phase trace correlates immutable copies without payload or pointer identity" {
    const original = Trace.begin(std.testing.io, true, "private body", .websocket);
    const copy = original.withSlot(42);
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("private body", &hash, .{});
    try std.testing.expectEqualSlices(u8, &hash, &copy.sha256);
    try std.testing.expectEqual(@as(u64, 0), original.slot);
    try std.testing.expectEqual(original.id, copy.id);
    inline for (std.meta.tags(Phase)) |phase| {
        var buf: [512]u8 = undefined;
        const formatted = try copy.formatAt(&buf, original.started_ns + 100, phase, 8192, 4096);
        try std.testing.expect(formatted != null);
        const line = formatted.?;
        try std.testing.expect(std.mem.indexOf(u8, line, "slot=42") != null);
        try std.testing.expect(std.mem.indexOf(u8, line, "elapsed_ns=100") != null);
        try std.testing.expect(std.mem.indexOf(u8, line, "private body") == null);
        try std.testing.expect(std.mem.indexOf(u8, line, @tagName(phase)) != null);
    }
    const sibling = Trace.begin(std.testing.io, true, "private body", .http);
    try std.testing.expect(sibling.id != original.id);
}

test "request phase trace has bounded formatting at maximum field widths" {
    const trace = Trace{ .id = std.math.maxInt(u64), .slot = std.math.maxInt(u64), .started_ns = std.math.maxInt(i96) };
    var buf: [512]u8 = undefined;
    _ = try trace.formatAt(&buf, std.math.maxInt(i96), .cancellation_signalled, std.math.maxInt(usize), std.math.maxInt(usize));
}

test "request phase trace classifies API surfaces without reflecting arbitrary paths" {
    try std.testing.expectEqual(Surface.chat, surfaceFor("/v1/chat/completions"));
    try std.testing.expectEqual(Surface.token_count, surfaceFor("/v1/chat/token-count"));
    try std.testing.expectEqual(Surface.responses, surfaceFor("/v1/responses"));
    try std.testing.expectEqual(Surface.other, surfaceFor("/private-secret-path"));
}
