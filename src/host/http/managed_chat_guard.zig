//! The guarded chat routes used by the local Memory client.
const std = @import("std");

pub const count_path = "/v1/chat/token-count";
pub const chat_path = "/v1/chat/completions";

// The deployed Memory client checks the literal status and body of the probes.
pub const count_probe = "{\"error\":{\"message\":\"X-MLX-Resident-Only: true is supported on POST /v1/chat/token-count\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":400}}";
pub const chat_probe = "{\"error\":{\"message\":\"X-MLX-Resident-Only: true is supported only on POST /v1/chat/completions\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":400}}";
pub const idle_probe = "{\"error\":{\"message\":\"X-MLX-Idle-Only: true is supported only on resident-only POST /v1/chat/completions\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":400}}";
pub const busy = "{\"error\":{\"message\":\"Idle-only chat was not admitted\",\"type\":\"model_busy\",\"param\":null,\"code\":409}}";

pub const Route = union(enum) {
    ordinary,
    remote_refused,
    invalid: []const u8,
    resident_count,
    resident_chat,
    idle_chat,
};

pub fn route(method: []const u8, path: []const u8, resident: ?[]const u8, idle: ?[]const u8, local: bool) Route {
    if (resident == null and idle == null) return .ordinary;
    if (!local) return .remote_refused;

    const is_post = std.mem.eql(u8, method, "POST");
    const is_chat = std.mem.eql(u8, path, chat_path);
    const is_count = std.mem.eql(u8, path, count_path);
    const resident_true = std.mem.eql(u8, resident orelse "", "true");
    if (idle) |value| {
        if (!resident_true or !is_post or !is_chat or !std.mem.eql(u8, value, "true")) return .{ .invalid = idle_probe };
        return .idle_chat;
    }
    if (!resident_true or !is_post or (!is_chat and !is_count)) {
        return .{ .invalid = if (is_count) count_probe else chat_probe };
    }
    return if (is_count) .resident_count else .resident_chat;
}

pub fn explicitBackgroundCap(value: ?std.json.Value, streaming: bool) ?u32 {
    if (streaming) return null;
    const cap = value orelse return null;
    if (cap != .integer or cap.integer <= 0) return null;
    return std.math.cast(u32, cap.integer);
}

test "managed chat guard preserves ordinary routes and binds exact local operations" {
    try std.testing.expect(route("OPTIONS", chat_path, null, null, false) == .ordinary);
    try std.testing.expect(route("POST", chat_path, null, null, true) == .ordinary);
    try std.testing.expect(route("POST", count_path, "true", null, true) == .resident_count);
    try std.testing.expect(route("POST", chat_path, "true", null, true) == .resident_chat);
    try std.testing.expect(route("POST", chat_path, "true", "true", true) == .idle_chat);
    try std.testing.expect(route("POST", chat_path, "true", "true", false) == .remote_refused);
    try std.testing.expectEqualStrings(count_probe, route("OPTIONS", count_path, "true", null, true).invalid);
    try std.testing.expectEqualStrings(chat_probe, route("OPTIONS", chat_path, "true", null, true).invalid);
    try std.testing.expectEqualStrings(idle_probe, route("OPTIONS", chat_path, "true", "true", true).invalid);
    try std.testing.expectEqualStrings(idle_probe, route("POST", chat_path, null, "true", true).invalid);
    try std.testing.expectEqualStrings(idle_probe, route("POST", count_path, "true", "true", true).invalid);
    try std.testing.expectEqualStrings(chat_probe, route("POST", "/v1/load-model", "true", null, true).invalid);
}

test "managed chat guard requires a positive explicit non-streaming background cap" {
    try std.testing.expectEqual(@as(?u32, 48), explicitBackgroundCap(.{ .integer = 48 }, false));
    try std.testing.expectEqual(@as(?u32, null), explicitBackgroundCap(null, false));
    try std.testing.expectEqual(@as(?u32, null), explicitBackgroundCap(.{ .integer = -1 }, false));
    try std.testing.expectEqual(@as(?u32, null), explicitBackgroundCap(.{ .integer = 0 }, false));
    try std.testing.expectEqual(@as(?u32, null), explicitBackgroundCap(.{ .integer = 48 }, true));
}
