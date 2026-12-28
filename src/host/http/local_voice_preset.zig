//! The Mac owner's optional reference for the existing warm-only speech route.
const std = @import("std");
const builtin = @import("builtin");

const max_preset_bytes = 2 * 1024 * 1024;

pub const Preset = struct {
    model: []const u8,
    ref_audio: []const u8,
};

/// Returns an owned exact model ID only for a top-level warm request without
/// a caller-supplied reference. Explicit references follow the original path.
pub fn requestedModel(allocator: std.mem.Allocator, body: []const u8) !?[]u8 {
    if (std.mem.indexOf(u8, body, "\"warm_only\"") == null) return null;
    const request = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer request.deinit();
    if (request.value != .object) return error.InvalidWarmRequest;
    const root = request.value.object;
    const warm = root.get("warm_only") orelse return null;
    if (warm != .bool or !warm.bool or root.contains("ref_audio")) return null;
    const model = root.get("model") orelse return error.InvalidWarmRequest;
    if (model != .string or model.string.len == 0) return error.InvalidWarmRequest;
    return try allocator.dupe(u8, model.string);
}

pub fn load(io: std.Io, allocator: std.mem.Allocator, path: []const u8, expected_model: []const u8) !std.json.Parsed(Preset) {
    if (comptime builtin.os.tag != .macos) return error.PresetUnavailable;
    if (!std.fs.path.isAbsolute(path) or std.mem.indexOfScalar(u8, path, 0) != null) return error.PresetUnavailable;
    const path_z = try std.posix.toPosixPath(path);
    // Reject a final symlink or special file without blocking on its contents.
    const fd = std.c.open(&path_z, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true, .NONBLOCK = true });
    if (fd < 0) return error.PresetUnavailable;
    const file: std.Io.File = .{ .handle = fd, .flags = .{ .nonblocking = true } };
    defer file.close(io);
    var metadata: std.c.Stat = undefined;
    if (std.c.fstat(fd, &metadata) != 0 or !std.c.S.ISREG(metadata.mode) or
        metadata.uid != std.c.geteuid() or metadata.mode & 0o077 != 0 or
        metadata.size <= 0 or metadata.size > max_preset_bytes) return error.PresetUnavailable;

    var buffer: [4096]u8 = undefined;
    var reader = file.reader(io, &buffer);
    const bytes = try reader.interface.allocRemaining(allocator, .limited(max_preset_bytes));
    defer allocator.free(bytes);
    const preset = try std.json.parseFromSlice(Preset, allocator, bytes, .{
        .allocate = .alloc_always,
        .ignore_unknown_fields = true,
    });
    errdefer preset.deinit();
    if (!std.mem.eql(u8, preset.value.model, expected_model)) return error.PresetModelMismatch;
    if (preset.value.ref_audio.len == 0) return error.PresetUnavailable;
    return preset;
}

test "preset-only voice warm request selects only an explicit model without caller audio" {
    const a = std.testing.allocator;
    const model = (try requestedModel(a, "{\"model\":\"fictional-voice\",\"warm_only\":true}")).?;
    defer a.free(model);
    try std.testing.expectEqualStrings("fictional-voice", model);
    try std.testing.expectEqual(@as(?[]u8, null), try requestedModel(a, "{\"input\":\"fictional\"}"));
    try std.testing.expectEqual(@as(?[]u8, null), try requestedModel(a, "{\"warm_only\":false}"));
    try std.testing.expectEqual(@as(?[]u8, null), try requestedModel(a, "{\"nested\":{\"warm_only\":true}}"));
    try std.testing.expectEqual(@as(?[]u8, null), try requestedModel(a, "{\"model\":\"fictional-voice\",\"warm_only\":true,\"ref_audio\":null}"));
    try std.testing.expectEqual(@as(?[]u8, null), try requestedModel(a, "{\"model\":\"fictional-voice\",\"warm_only\":true,\"ref_audio\":\"caller fixture\"}"));
    try std.testing.expectError(error.InvalidWarmRequest, requestedModel(a, "{\"warm_only\":true}"));
}

test "preset-only voice warm owner file is bounded and matched to the exact model" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(io, "voice.json", .{ .permissions = .fromMode(0o600) });
    defer file.close(io);
    try file.writeStreamingAll(io, "{\"model\":\"fictional-voice\",\"ref_audio\":\"UklGRigAAABXQVZFZm10IBAAAAABAAEAwF0AAIC7AAACABAAZGF0YQQAAAAAAAEA\",\"ref_text\":\"fictional reference\"}");
    const path = try tmp.dir.realPathFileAlloc(io, "voice.json", a);
    defer a.free(path);
    const exact = try load(io, a, path, "fictional-voice");
    defer exact.deinit();
    try std.testing.expectEqualStrings("fictional-voice", exact.value.model);
    try std.testing.expect(exact.value.ref_audio.len > 0);
    try std.testing.expectError(error.PresetModelMismatch, load(io, a, path, "another-voice"));
    try std.testing.expectError(error.PresetUnavailable, load(io, a, "relative.json", "fictional-voice"));
    try tmp.dir.symLink(io, "voice.json", "redirect.json", .{});
    const link = try std.fs.path.join(a, &.{ std.fs.path.dirname(path).?, "redirect.json" });
    defer a.free(link);
    try std.testing.expectError(error.PresetUnavailable, load(io, a, link, "fictional-voice"));
    try file.setPermissions(io, .fromMode(0o644));
    try std.testing.expectError(error.PresetUnavailable, load(io, a, path, "fictional-voice"));
}
