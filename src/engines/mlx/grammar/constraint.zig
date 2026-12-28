//! Grammar constraints on generation: schema state, forced transitions and their commit.
const Transformer = @import("../transformer.zig").Transformer;
const SamplingParams = @import("../../../sdk/request/request.zig").SamplingParams;
const sampleRows = @import("../sampling/lazy.zig").sampleRows;
const io_util = @import("../../../sdk/util/io_util.zig");
const std = @import("std");
const env = @import("../../../env.zig");
const mlx = @import("../../../mlx/ffi.zig");
const tokenizer_mod = @import("../../../sdk/tokenizer/tokenizer.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const plugin_driver = @import("../plugin/driver.zig");
const log = @import("../../../sdk/util/log.zig");
const json_grammar = @import("../../../sdk/grammar/json_grammar.zig");
const json_schema = @import("../../../sdk/grammar/json_schema.zig");
const token_mask = @import("../../../sdk/grammar/token_mask.zig");
const rp_mod = @import("../../../sdk/grammar/protocol.zig");
const testing = std.testing;
const Generator = @import("../generate/generator.zig").Generator;
const generate = @import("../generate/oneshot.zig").generate;

pub const Constraint = @import("../../../sdk/grammar/constraint.zig").Constraint;
pub const SchemaConstraint = @import("../../../sdk/grammar/constraint.zig").SchemaConstraint;
pub const forcedBoundaryCanContinue = @import("../../../sdk/grammar/constraint.zig").forcedBoundaryCanContinue;

pub fn hasPrePayloadConstraint(self: *const Generator) bool {
    const constraint = self.sampling.constraint orelse return false;
    return constraint.proto != null and constraint.pstate.phase != .json_body;
}

/// The pending reasoning→payload boundary, consumed by the scheduler when
/// it publishes the token that carries it (same delivery path as the
/// token itself, so a streaming reader cannot see one without the other).
pub fn takeConstraintSpan(self: *Generator) ?rp_mod.ConstraintSpan {
    const span = self.sampling.constraint orelse return null;
    const s = span.pending_span orelse return null;
    span.pending_span = null;
    return s;
}

pub const ConstraintRecovery = union(enum) {
    /// One forced token was committed through the live forward path; the
    /// caller publishes it like a sampled token.
    committed: u32,
    /// The choice state recovers by answering directly: nothing to
    /// commit, the next sample is JSON-masked.
    activated,
    /// The remaining transition does not fit the completion allowance.
    refused,
};

/// Force the reasoning→constrained transition when the protocol has not
/// reached the JSON body: a reasoning loop, premature EOS, or terminal
/// padding recovers into a valid final answer when the remaining
/// completion allowance fits the WHOLE remaining transition plus one
/// answer token. Commits at most one forced token per call (the next
/// tick drains the rest), so cancellation, stop sequences, inference
/// errors, and stalled forwards keep their usual precedence.
pub fn forceConstraintTransition(self: *Generator, allocator: std.mem.Allocator) !ConstraintRecovery {
    const constraint = self.sampling.constraint orelse return .refused;
    const proto = constraint.proto orelse return .refused;
    if (self.mtp != null) try self.leaveReasoningMtp(allocator);
    self.constraint_token_selected = false;
    std.debug.assert(!self.has_pending_token);

    switch (constraint.pstate.phase) {
        .json_body => return .refused,
        .choice => {
            if (constraint.pstate.open_cursor == 0) {
                // The model never committed a channel and emitted no
                // opener bytes: a direct constrained answer needs no
                // transition token at all. The pending logits stay —
                // they are the distribution the next JSON-masked sample
                // reads.
                constraint.pstate.phase = .json_body;
                constraint.pstate.recovering = false;
                constraint.pending_span = .{ .token_index = @intCast(self.generated_ids.items.len), .byte_offset = 0 };
                self.loop_guard_start = self.generated_ids.items.len;
                log.info("[grammar] reasoning loop at the channel choice; enforcing JSON schema immediately\n", .{});
                return .activated;
            }
            // Opener bytes are already in the output: starting the JSON
            // here would strand them (the response split reads them as an
            // unclosed opener and files the answer as reasoning).
            // Complete the opener, close it, then constrain. Fall through
            // to the shared planner below.
            log.info("[grammar] completing the generated reasoning opener before the boundary\n", .{});
            if (!constraint.pstate.recovering) {
                var planned: [rp_mod.MAX_TRANSITION_TOKENS]u32 = undefined;
                const planned_len = proto.planRecovery(&constraint.pstate, &planned) orelse return .refused;
                if (!forcedBoundaryCanContinue(self.completion_tokens, self.max_tokens, planned_len)) return .refused;
                constraint.pstate.recovering = true;
                constraint.pstate.forced_cursor = 0;
                constraint.pstate.pending_len = @intCast(planned_len);
                @memcpy(constraint.pstate.pending[0..planned_len], planned[0..planned_len]);
            }
            return .{ .committed = try self.commitForcedConstraintToken(allocator, constraint) };
        },
        .reasoning, .header => {
            if (!constraint.pstate.recovering) {
                var planned: [rp_mod.MAX_TRANSITION_TOKENS]u32 = undefined;
                const planned_len = proto.planRecovery(&constraint.pstate, &planned) orelse return .refused;
                if (!forcedBoundaryCanContinue(self.completion_tokens, self.max_tokens, planned_len)) return .refused;
                constraint.pstate.recovering = true;
                constraint.pstate.forced_cursor = 0;
                constraint.pstate.pending_len = @intCast(planned_len);
                @memcpy(constraint.pstate.pending[0..planned_len], planned[0..planned_len]);
            }
            return .{ .committed = try self.commitForcedConstraintToken(allocator, constraint) };
        },
    }
}

/// Commit ONE canonical transition token through the live model state,
/// then leave its logits pending for the next sample. Called once per
/// scheduler tick while `pstate.recovering` drains.
pub fn commitForcedConstraintToken(self: *Generator, allocator: std.mem.Allocator, constraint: *Constraint) !u32 {
    if (self.has_pending_logits) {
        _ = mlx.mlx_array_free(self.pending_logits);
        self.has_pending_logits = false;
    }
    const seq = constraint.pstate.pending[0..constraint.pstate.pending_len];
    const tok = seq[constraint.pstate.forced_cursor];
    constraint.pstate.forced_cursor += 1;

    try self.generated_ids.append(allocator, tok);
    self.loop_guard_start = self.generated_ids.items.len;
    self.next_token_id = tok;
    self.advanceStep(1);
    self.consecutive_pad = 0;

    const tok_i32: i32 = @intCast(tok);
    const tok_shape = [_]c_int{ 1, 1 };
    const tok_input = mlx.mlx_array_new_data(&tok_i32, &tok_shape, 2, .int32);
    defer _ = mlx.mlx_array_free(tok_input);
    const next_logits = try self.xfm.forwardWith(&self.ctx, tok_input);
    const arr = [_]mlx.mlx_array{next_logits};
    const vec = mlx.mlx_vector_array_new_data(&arr, 1);
    _ = mlx.mlx_async_eval(vec);
    _ = mlx.mlx_vector_array_free(vec);
    self.pending_logits = next_logits;
    self.has_pending_logits = true;

    if (constraint.pstate.forced_cursor >= seq.len) {
        // The transition drained: the next sample is the first constrained
        // payload token. Reset the repetition window at the final-body
        // transition so the drained sequence cannot re-trigger recovery.
        constraint.pstate.recovering = false;
        constraint.pstate.phase = .json_body;
        constraint.grammar.allowLeadingSeparator();
        constraint.pending_span = .{ .token_index = @intCast(self.generated_ids.items.len), .byte_offset = 0 };
        self.loop_guard_start = self.generated_ids.items.len;
    }
    return tok;
}

// ── tests ──

test "forced recovery leaves room for the whole transition and one answer token" {
    try std.testing.expect(forcedBoundaryCanContinue(0, 2, 1));
    try std.testing.expect(forcedBoundaryCanContinue(8, 10, 1));
    try std.testing.expect(!forcedBoundaryCanContinue(0, 1, 1));
    try std.testing.expect(!forcedBoundaryCanContinue(9, 10, 1));
    // A multi-token transition plans against the WHOLE sequence.
    try std.testing.expect(forcedBoundaryCanContinue(0, 4, 3));
    try std.testing.expect(!forcedBoundaryCanContinue(0, 3, 3));
    // An in-place activation needs no transition token.
    try std.testing.expect(forcedBoundaryCanContinue(0, 1, 0));
}

test "constrained generation returns one logprob entry per token, paired with that token" {
    // Bar: a json_schema request with logprobs gets an entry for every returned token, describing it.
    const path = env.get(.LOGPROBS_TEST_MODEL) orelse return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(path);
    var config = try model_mod.parseConfig(io, a, dir);
    defer config.deinit(a);
    var xfm = try plugin_driver.load(io, a, &config, dir, mlx.gpuStream());
    defer xfm.deinit();
    var tok = try tokenizer_mod.loadTokenizer(io, a, dir);
    defer tok.deinit();
    var token_bytes = try token_mask.build(a, &tok);
    defer token_bytes.deinit();

    const schema_src =
        \\{"type":"object","properties":{"a":{"type":"string","enum":["yes","no"]}},"required":["a"],"additionalProperties":false}
    ;
    var schema = try std.json.parseFromSlice(std.json.Value, a, schema_src, .{});
    defer schema.deinit();
    var sc: SchemaConstraint = undefined;
    try sc.initFromValue(a, schema.value, &token_bytes);
    defer sc.deinit();

    const prompt = try tok.encode(a, "Answer yes or no in JSON: is water wet?\n");
    defer a.free(prompt);
    const result = try generate(io, a, &xfm, &tok, prompt, 16, .{ .temperature = 0, .constraint = &sc.constraint }, config.eosTokenSlice(), 0, 5);
    defer {
        a.free(result.text);
        a.free(result.token_ids);
        if (result.logprobs) |lps| {
            for (lps) |lp| a.free(lp.top_logprobs);
            a.free(lps);
        }
    }

    const lps = result.logprobs orelse return error.NoLogprobs;
    try testing.expect(result.token_ids.len > 0);
    try testing.expectEqual(result.token_ids.len, lps.len);
    var paired: usize = 0;
    for (result.token_ids, lps) |id, lp| {
        try testing.expect(lp.token_logprob <= 0);
        for (lp.top_logprobs) |alt| {
            if (alt.token_id != id) continue;
            try testing.expectApproxEqAbs(alt.logprob, lp.token_logprob, 1e-5);
            paired += 1;
        }
    }
    try testing.expect(paired > 0);
}

test "schema priming resumes the token mask and admits EOS only at acceptance" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}
    , .{});
    defer parsed.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    const al = arena.allocator();
    const words = [_]?[]const u8{ try al.dupe(u8, "\""), try al.dupe(u8, "}"), null };
    var tb = try token_mask.TokenBytes.init(arena, &words, 2);
    defer tb.deinit();
    var sc: SchemaConstraint = undefined;
    try sc.initFromValue(a, parsed.value, &tb);
    defer sc.deinit();
    try sc.prime("{\"a\":");
    _ = try token_mask.buildMask(&sc.grammar, &tb, sc.mask_buf);
    try std.testing.expect(sc.mask_buf[0]);
    try std.testing.expect(!sc.mask_buf[1]);
    try std.testing.expect(!sc.mask_buf[2]);
    try sc.prime("\"hello\"}");
    try std.testing.expect(sc.grammar.isComplete());
    _ = try token_mask.buildMask(&sc.grammar, &tb, sc.mask_buf);
    try std.testing.expect(sc.mask_buf[2]);
    try std.testing.expect(sc.constraint.primedComplete());
}

test "schema priming invalid prefixes poison the grammar without producing a mask" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}
    , .{});
    defer parsed.deinit();
    for ([_][]const u8{ "{\"a\": }", "{\"a\":\"\x00", "{\"a\":\"\x01", "{\"a\":\"\xff", "{\"a\":\"\xc3" }) |prefix| {
        const arena = std.heap.ArenaAllocator.init(a);
        var tb = try token_mask.TokenBytes.init(arena, &.{null}, 0);
        defer tb.deinit();
        var sc: SchemaConstraint = undefined;
        try sc.initFromValue(a, parsed.value, &tb);
        defer sc.deinit();
        try std.testing.expectError(error.InvalidSchemaPrefix, sc.prime(prefix));
        try std.testing.expect(sc.grammar.isDead());
        try std.testing.expectError(error.DeadGrammar, token_mask.buildMask(&sc.grammar, &tb, sc.mask_buf));
    }
}

test "schema priming complete prefixes stop without generating or charging a token" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"object\"}", .{});
    defer parsed.deinit();
    const arena = std.heap.ArenaAllocator.init(a);
    var tb = try token_mask.TokenBytes.init(arena, &.{null}, 0);
    defer tb.deinit();
    var sc: SchemaConstraint = undefined;
    try sc.initFromValue(a, parsed.value, &tb);
    defer sc.deinit();
    try sc.prime("{}");
    // This runs the actual generator's early-stop arm, before any MLX access.
    var gen: Generator = undefined;
    gen.sampling = .{ .constraint = &sc.constraint };
    try std.testing.expectEqual(@as(?u32, null), try gen.nextConstrainedToken(a));
    try std.testing.expect(gen.done);
    try std.testing.expectEqualStrings("stop", gen.finish_reason);
}

test "schema priming is rejected before the reasoning boundary" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"object\"}", .{});
    defer parsed.deinit();
    const arena = std.heap.ArenaAllocator.init(a);
    var tb = try token_mask.TokenBytes.init(arena, &.{null}, 0);
    defer tb.deinit();
    var sc: SchemaConstraint = undefined;
    try sc.initFromValue(a, parsed.value, &tb);
    defer sc.deinit();
    var proto = rp_mod.Protocol.jsonOnly();
    sc.deferWithProtocol(&proto);
    sc.constraint.pstate.phase = .reasoning;
    try std.testing.expectError(error.SchemaPrefixBeforeBoundary, sc.prime("{"));
    sc.constraint.pstate.phase = .json_body;
    try sc.prime("{");
    try std.testing.expect(!sc.constraint.primedComplete());
}

test "phase-aware MTP stops before protocol progress and leaves the grammar untouched" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"object\"}", .{});
    defer parsed.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    const al = arena.allocator();
    const text = [_][]const u8{ "", "thinking", "</think>", "</thi", "</think>{", "</think>garbage" };
    var words: [7]?[]const u8 = undefined;
    for (text, 0..) |word, i| words[i] = try al.dupe(u8, word);
    words[6] = null;
    var tb = try token_mask.TokenBytes.init(arena, &words, 6);
    defer tb.deinit();
    var sc: SchemaConstraint = undefined;
    try sc.initFromValue(a, parsed.value, &tb);
    defer sc.deinit();
    var proto = rp_mod.Protocol.jsonOnly();
    proto.closer_atomic = 6;
    sc.constraint.proto = &proto;
    sc.constraint.pstate = rp_mod.State.initPromptOpened();
    try std.testing.expect(sc.constraint.reasoningMtpEligible());
    try std.testing.expect(sc.constraint.reasoningMtpTokenSafe(1, &.{6}));
    for ([_]u32{ 0, 2, 3, 4, 5, 6 }) |id|
        try std.testing.expect(!sc.constraint.reasoningMtpTokenSafe(id, &.{6}));
    try std.testing.expectEqual(@as(u32, 2), sc.constraint.reasoningMtpPrefix(&.{ 1, 1, 4, 1 }, &.{6}));
    sc.constraint.reasoning_budget = 2;
    try std.testing.expect(!sc.constraint.reasoningBudgetDue());
    try std.testing.expectEqual(@as(u32, 2), sc.constraint.reasoningMtpPrefix(&.{ 1, 1, 1, 1 }, &.{6}));
    _ = rp_mod.observeProtocolToken(&proto, &sc.constraint.pstate, 1, text[1]);
    try std.testing.expectEqual(@as(u32, 1), sc.constraint.reasoningMtpPrefix(&.{ 1, 1 }, &.{6}));
    _ = rp_mod.observeProtocolToken(&proto, &sc.constraint.pstate, 1, text[1]);
    try std.testing.expect(sc.constraint.reasoningBudgetDue());
    try std.testing.expect(!sc.constraint.reasoningMtpEligible());
    try std.testing.expect(!sc.grammar.isComplete());
    try std.testing.expect(!sc.grammar.isDead());
    try std.testing.expectEqual(rp_mod.Phase.reasoning, sc.constraint.pstate.phase);
    sc.constraint.pstate.close_match = 1;
    try std.testing.expect(!sc.constraint.reasoningMtpEligible());
    sc.constraint.pstate.close_match = 0;
    sc.constraint.pstate.recovering = true;
    try std.testing.expect(!sc.constraint.reasoningMtpEligible());
    sc.constraint.pstate.recovering = false;
    sc.constraint.pstate.phase = .json_body;
    try std.testing.expect(!sc.constraint.reasoningMtpEligible());
}

test "phase-aware MTP serial handoff consumes the selected boundary once without another draw" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"object\",\"additionalProperties\":false}", .{});
    defer parsed.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    const al = arena.allocator();
    const text = [_][]const u8{ "", "reasoning", "</think>{}", "</think>garbage", "</think>" };
    var words: [6]?[]const u8 = undefined;
    for (text, 0..) |word, i| words[i] = try al.dupe(u8, word);
    words[5] = null;
    var tb = try token_mask.TokenBytes.init(arena, &words, 5);
    defer tb.deinit();
    var sc: SchemaConstraint = undefined;
    try sc.initFromValue(a, parsed.value, &tb);
    defer sc.deinit();
    var proto = rp_mod.Protocol.jsonOnly();
    proto.closer_span_candidates = &.{ 2, 3, 4 };
    sc.constraint.proto = &proto;
    sc.constraint.pstate = rp_mod.State.initPromptOpened();
    try std.testing.expectEqual(@as(usize, 1), try rp_mod.applyReasoningMask(&proto, &sc.constraint.pstate, &sc.grammar, &tb, sc.mask_buf));
    try std.testing.expect(sc.mask_buf[2]);
    try std.testing.expect(!sc.mask_buf[3]);
    var xfm: Transformer = undefined; // no forward is permitted after this one-token budget
    var gen: Generator = .{
        .xfm = &xfm,
        .ctx = undefined,
        .tok = undefined,
        .next_token_id = 2,
        .step = 0,
        .max_tokens = 1,
        .sampling = .{ .constraint = &sc.constraint, .draw = 7 },
        .prompt_tokens = 0,
        .completion_tokens = 0,
        .finish_reason = "length",
        .done = false,
        .eos_token_ids = &.{5},
        .generated_ids = .empty,
        .timeout_ns = 0,
        .timer = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io()),
        .pending_logits = mlx.mlx_array_new(),
        .has_pending_logits = true,
        .constraint_token_selected = true,
    };
    defer gen.generated_ids.deinit(a);
    const block = (try gen.nextMtp(a)).?;
    defer a.free(block.tokens);
    try std.testing.expectEqualSlices(u32, &.{2}, block.tokens);
    try std.testing.expectEqual(@as(usize, 7), gen.sampling.draw);
    try std.testing.expectEqual(@as(u32, 1), gen.completion_tokens);
    try std.testing.expectEqualSlices(u32, &.{2}, gen.generated_ids.items);
    try std.testing.expect(sc.grammar.isComplete());
    try std.testing.expect(gen.mtp_head_released);
    try std.testing.expect(!gen.constraint_token_selected);
    const span = gen.takeConstraintSpan().?;
    try std.testing.expectEqual(@as(u32, 0), span.token_index);
    try std.testing.expectEqual(@as(u32, 8), span.byte_offset);
    try std.testing.expect((try gen.nextMtp(a)) == null);
}

test "phase-aware batched reasoning isolates schemas and retains each raw handoff row" {
    const a = std.testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var arena = std.heap.ArenaAllocator.init(a);
    const al = arena.allocator();
    const text = [_][]const u8{ "", "reasoning", "</think>{}", "</think>[]", "</think>garbage" };
    var words: [6]?[]const u8 = undefined;
    for (text, 0..) |word, i| words[i] = try al.dupe(u8, word);
    words[5] = null;
    var tb = try token_mask.TokenBytes.init(arena, &words, 5);
    defer tb.deinit();
    var proto = rp_mod.Protocol.jsonOnly();
    proto.closer_span_candidates = &.{ 2, 3, 4 };
    var xfm: Transformer = undefined;
    xfm.s = s;
    const scores = [_]f32{ -100, -100, 100, 100, 1000, -100 };
    const raw = mlx.mlx_array_new_data(&scores, &[_]c_int{ 1, 1, 6 }, 3, .float32);
    defer _ = mlx.mlx_array_free(raw);
    for ([_][]const u8{ "object", "array" }, 0..) |kind, i| {
        const schema = try std.fmt.allocPrint(a, "{{\"type\":\"{s}\"}}", .{kind});
        defer a.free(schema);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, schema, .{});
        defer parsed.deinit();
        var sc: SchemaConstraint = undefined;
        try sc.initFromValue(a, parsed.value, &tb);
        defer sc.deinit();
        sc.constraint.proto = &proto;
        sc.constraint.pstate = rp_mod.State.initPromptOpened();
        var gen: Generator = .{
            .xfm = &xfm,
            .ctx = undefined,
            .tok = undefined,
            .next_token_id = 1,
            .step = 0,
            .max_tokens = 2,
            .sampling = .{ .constraint = &sc.constraint, .temperature = 0 },
            .prompt_tokens = 0,
            .completion_tokens = 0,
            .finish_reason = "length",
            .done = false,
            .eos_token_ids = &.{5},
            .generated_ids = .empty,
            .timeout_ns = 0,
            .timer = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io()),
            .pending_logits = mlx.mlx_array_new(),
            .has_pending_logits = true,
            .constraint_token_selected = true,
        };
        defer gen.generated_ids.deinit(a);
        try std.testing.expect(gen.reasoningBatchReady());
        const row = try gen.reasoningBatchRow(a, raw);
        defer _ = mlx.mlx_array_free(row);
        var id: [1]i32 = undefined;
        var params = [_]SamplingParams{gen.sampling};
        try sampleRows(&id, &.{row}, &params, s);
        gen.sampling.draw = params[0].draw;
        try std.testing.expectEqual(@as(i32, @intCast(2 + i)), id[0]);
        try mlx.check(mlx.mlx_array_eval(gen.pending_logits));
        try std.testing.expectEqual(@as(f32, 1000), mlx.mlx_array_data_float32(gen.pending_logits).?[4]);
        try std.testing.expect(!sc.grammar.isComplete());
        try gen.generated_ids.append(a, 1);
        gen.advanceStep(1);
        gen.next_token_id = @intCast(id[0]);
        try std.testing.expect(!gen.reasoningBatchReady());
        const draw = gen.sampling.draw;
        const block = (try gen.nextMtp(a)).?;
        defer a.free(block.tokens);
        try std.testing.expectEqual(draw, gen.sampling.draw);
        try std.testing.expect(sc.grammar.isComplete());
        try std.testing.expectEqual(@as(u32, 2), gen.completion_tokens);
    }
}

test "refused reasoning boundary retains logits for the next sample" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"object\"}", .{});
    defer parsed.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    const al = arena.allocator();
    var words: [2]?[]const u8 = .{ try al.dupe(u8, "thinking"), null };
    var tb = try token_mask.TokenBytes.init(arena, &words, 1);
    defer tb.deinit();
    var sc: SchemaConstraint = undefined;
    try sc.initFromValue(a, parsed.value, &tb);
    defer sc.deinit();
    var proto = rp_mod.Protocol.jsonOnly();
    proto.closer_atomic = 1;
    sc.constraint.proto = &proto;
    sc.constraint.pstate = rp_mod.State.initPromptOpened();
    var xfm: Transformer = undefined; // refused transitions must not forward
    var gen: Generator = .{
        .xfm = &xfm,
        .ctx = undefined,
        .tok = undefined,
        .next_token_id = 0,
        .step = 0,
        .max_tokens = 1,
        .sampling = .{ .constraint = &sc.constraint },
        .prompt_tokens = 0,
        .completion_tokens = 0,
        .finish_reason = "length",
        .done = false,
        .eos_token_ids = &.{1},
        .generated_ids = .empty,
        .timeout_ns = 0,
        .timer = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io()),
        .pending_logits = mlx.mlx_array_new(),
        .has_pending_logits = true,
    };
    defer if (gen.has_pending_logits) {
        _ = mlx.mlx_array_free(gen.pending_logits);
    };
    try std.testing.expectEqual(Generator.ConstraintRecovery.refused, try gen.forceConstraintTransition(a));
    try std.testing.expect(gen.has_pending_logits);
    try std.testing.expect(!sc.constraint.pstate.recovering);
}
