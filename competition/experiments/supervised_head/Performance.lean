import Lean

/-! Qwen3 LoRA output projection. Check with Lean 4.35.0, using only its distribution.
From the repository root, run
    lean --run competition/experiments/supervised_head/Performance.lean
The report accepts optional paths to measurements.json and projection_window.json.
It checks the goals against the saved timings and the actual H100 head tensors.
The theorems use natural numbers for counts and ticks (the tick unit is arbitrary). -/

namespace SupervisedHead

/-- The probe keeps a final, ignored logit for the label shift. An empty target mask
    takes the original dense path. A valid sequence has at most length - 1 targets. -/
def keptRows (length targets : Nat) : Nat := if targets = 0 then length else targets + 1

theorem keptRows_le (length targets : Nat) (h : targets < length) :
    keptRows length targets ≤ length := by
  unfold keptRows
  split <;> omega

/-- All decoder inputs keep their original batch and sequence axes. At the output
    head a partially supervised batch packs its predictions into one sequence and
    appends one ignored row for the causal label shift. Empty and full masks use
    the ordinary dense head. The first target in each input sequence is excluded. -/
def packedRows (batch length targets : Nat) :=
  if targets = 0 ∨ targets = batch * (length - 1) then batch * length else targets + 1

theorem packedRows_le_dense (batch length targets : Nat) (valid : targets ≤ batch * (length - 1)) :
    packedRows batch length targets ≤ batch * length := by
  have bound := Nat.mul_le_mul_left batch (Nat.sub_le length 1)
  unfold packedRows
  split <;> omega

/-- If rows with different label masks instead shared one list of columns, every
    sequence would project the union and a final sentinel. Packing incurs just one
    sentinel for the whole batch and never costs more rows on the compact path. -/
theorem packedRows_le_column_union (batch length targets columns : Nat) (hb : 0 < batch)
    (someTargets : targets ≠ 0) (partialMask : targets ≠ batch * (length - 1))
    (coverage : targets ≤ batch * columns) :
    packedRows batch length targets ≤ batch * (columns + 1) := by
  simp [packedRows, someTargets, partialMask, Nat.mul_add]
  omega

def logitBytes (rows vocab elementBytes : Nat) : Nat := rows * (vocab * elementBytes)

/-- On the tiled CE path, one FP32 copy of the scores for a contiguous token block
    has at most this payload. BF16 output scores, gradients, native kernel scratch
    and model activations contribute separately to the measured GPU peak. -/
theorem tile_fp32_payload_bound (rows tileRows vocab : Nat) :
    logitBytes (min rows tileRows) vocab 4 ≤ logitBytes tileRows vocab 4 :=
  Nat.mul_le_mul_right (vocab * 4) (Nat.min_le_right rows tileRows)

example : logitBytes 1024 151936 4 = 622329856 := by decide

/-- For an FP32 log-sum-exp saved once per prediction, the corresponding dense
    FP32 score plane has exactly vocab times the payload. This counts only those
    two tensors, independently of BF16 logits, gradients and the backbone. -/
theorem score_plane_to_row_statistics (rows vocab : Nat) :
    logitBytes rows vocab 4 = logitBytes rows 1 4 * vocab := by
  simp only [logitBytes, Nat.one_mul]
  ac_rfl

theorem payload_saved (rows kept vocab elementBytes : Nat) :
    logitBytes rows vocab elementBytes - logitBytes kept vocab elementBytes =
    (rows - kept) * (vocab * elementBytes) := (Nat.sub_mul ..).symm

/-- Two phases with a shared, fixed background. A competing peak can hide any
    fraction of the saving on one tensor. Additional changing buffers need their own terms. -/
theorem peak_saving_range (other live full compact : Nat) (h : compact ≤ full) :
    max other (live + compact) ≤ max other (live + full) ∧
    max other (live + full) - max other (live + compact) ≤ full - compact := by omega

/-- Baseline uses all rows with zero extra ticks. Across the chosen window the model
    charges a common cost per projected row. Fixed ticks can include any unchanged work. -/
def stepTicks (fixed perRow rows extra : Nat) : Nat := fixed + rows * perRow + extra

theorem minimum_ticks (fixed perRow kept extra : Nat) :
    stepTicks fixed perRow kept 0 ≤ stepTicks fixed perRow kept extra := by
  simp [stepTicks]

theorem saved_ticks (fixed perRow rows kept extra : Nat) (h : kept ≤ rows) :
    stepTicks fixed perRow kept extra + (rows - kept) * perRow =
    stepTicks fixed perRow rows 0 + extra := by
  have hsum : kept * perRow + (rows - kept) * perRow = rows * perRow := by
    rw [← Nat.add_mul, Nat.add_sub_of_le h]
  unfold stepTicks
  omega

/-- For positive denominators this says baseline/candidate ≤ rows/kept.
    The upper bound is attained with zero fixed work and zero selection overhead. -/
theorem row_speedup_ceiling (fixed perRow rows kept extra : Nat) (h : kept ≤ rows) :
    stepTicks fixed perRow rows 0 * kept ≤ stepTicks fixed perRow kept extra * rows := by
  have hfixed := Nat.mul_le_mul_left fixed h
  have hprod : rows * perRow * kept = kept * perRow * rows := by ac_rfl
  simp only [stepTicks, Nat.add_zero, Nat.add_mul]
  omega

theorem row_ceiling_attained (perRow rows kept : Nat) :
    stepTicks 0 perRow rows 0 * kept = stepTicks 0 perRow kept 0 * rows := by
  simp only [stepTicks, Nat.zero_add, Nat.add_zero]
  ac_rfl

/-- A throughput gain of at least 5% means 21 candidate ticks ≤ 20 baseline ticks.
    This is an exact break-even condition on the baseline work that can be skipped. -/
theorem five_percent_iff (fixed perRow rows kept extra : Nat) (h : kept ≤ rows) :
    21 * stepTicks fixed perRow kept extra ≤ 20 * stepTicks fixed perRow rows 0 ↔
    stepTicks fixed perRow rows 0 + 21 * extra ≤ 21 * ((rows - kept) * perRow) := by
  have := saved_ticks fixed perRow rows kept extra h
  omega

/-- Seven dense base matrices per decoder layer: Q, K, V, O and gate, up, down.
    The separate vocab projection is tied to embeddings and used once in the forward
    and once for the input gradient. Dimensions are from the pinned config at
    https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/config.json -/
def backboneWeights := 36 * 2560 * (2 * (32 * 128) + 2 * (8 * 128) + 3 * 9728)
def vocabWeights := 2560 * 151936

/-- Count one dense BF16 forward and one input-gradient GEMM per frozen matrix,
    at two FLOPs per multiply-add. Leave out attention products, LoRA, recomputation,
    data movement and the optimizer to obtain an optimistic compute-only ceiling. -/
def linearFlops (rows kept : Nat) := 4 * (backboneWeights * rows + vocabWeights * kept)

/-- Any sustained token rate is limited by the required FLOPs and device capacity.
    The rate is in tokens/second and time in ns. The capacity hypothesis is explicit. -/
theorem compute_ceiling (rows kept otherFlops timeNs peakPerNs rate : Nat)
    (capacity : linearFlops rows kept + otherFlops ≤ timeNs * peakPerNs)
    (sustained : rate * timeNs ≤ rows * 10^9) :
    rate * linearFlops rows kept ≤ rows * 10^9 * peakPerNs := by
  calc
    _ ≤ rate * (timeNs * peakPerNs) := Nat.mul_le_mul_left rate (by omega)
    _ = rate * timeNs * peakPerNs := (Nat.mul_assoc ..).symm
    _ ≤ _ := Nat.mul_le_mul_right peakPerNs sustained

/-- H100 SXM dense BF16 rating assumed for the hardware scenario, in FLOPs per ns.
    Source: https://developer.nvidia.com/blog/?p=108259 -/
def peakFlopsPerNs := 989000

/-- Integer certificate for the hardware ceiling rounded down to whole tokens/s. -/
def bracketsRoof (rows kept floorRate : Nat) : Prop :=
  floorRate * linearFlops rows kept ≤ rows * 10^9 * peakFlopsPerNs ∧
  rows * 10^9 * peakFlopsPerNs < (floorRate + 1) * linearFlops rows kept

example : backboneWeights = 3633315840 ∧ vocabWeights = 388956160 := by decide
example : bracketsRoof 11264 9126 62619 := by unfold bracketsRoof; decide
example : bracketsRoof 90112 68239 62947 := by unfold bracketsRoof; decide

open Lean

structure Timings where
  projection : Float
  loss : Float
  metrics : Float
  deriving FromJson

structure Profile where
  step : Nat
  supervised : Nat
  logit_shape : List Nat
  forward_ms : Timings
  deriving FromJson

structure Trial where
  seq : Nat
  variant : String
  «repeat» : Nat
  measured_from_step : Nat
  step_times_s : List Float
  profiles : List Profile
  batch_sha256 : String
  deriving FromJson

structure OutputTensor where
  step : Nat
  shape : List Nat
  dtype : String
  bytes : Nat
  deriving FromJson

structure OutputTrace where
  seq : Nat
  variant : String
  batch_sha256 : String
  num_steps : Nat
  measured_from_step : Nat
  gpu_name : String
  projection_outputs : List OutputTensor
  deriving FromJson

def fieldAs [FromJson α] (j : Json) (key : String) : Except String α := do
  fromJson? (← j.getObjVal? key)

/-- Check every tensor at the module boundary against the original labels and batch digest.
    Accumulate the actual output rows and bytes only over the throughput window. -/
def checkTrace (traces : List OutputTrace) (base : Trial) (counts : List Nat)
    (variant : String) : Except String (Nat × Nat) := do
  let [trace] := traces.filter (fun t => t.seq == base.seq && t.variant == variant)
    | throw s!"expected exactly one {base.seq} {variant} trace"
  unless trace.batch_sha256 == base.batch_sha256 && base.batch_sha256.length == 64 &&
      trace.num_steps == counts.length && trace.projection_outputs.length == counts.length &&
      trace.measured_from_step == base.measured_from_step && trace.gpu_name == "NVIDIA H100 80GB HBM3" do
    throw s!"{base.seq} {variant}: mismatched run, batch digest or step range"
  let mut rows := 0
  let mut bytes := 0
  for ((out, n), i) in (trace.projection_outputs.zip counts).zipIdx do
    let expected := if variant == "base" then base.seq else keptRows base.seq n
    unless out.step == i+1 && out.shape == [1, expected, 151936] && out.dtype == "torch.bfloat16" &&
        out.bytes == logitBytes expected 151936 2 do
      throw s!"{base.seq} {variant} step {i+1}: unexpected logits shape, dtype or payload"
    if out.step >= trace.measured_from_step then
      rows := rows + expected
      bytes := bytes + out.bytes
  return (rows, bytes)

/-- Published acceptance values, expressed in units of the last displayed decimal place. -/
structure Targets where
  skippedBp : Nat
  rowSpeedMilli : Nat
  shareBp : Nat
  forwardGainBp : Nat
  savedMilliGiB : Nat

def roundRatio (numerator denominator : Nat) := (2 * numerator + denominator) / (2 * denominator)

def report (data : Json) (traces : List OutputTrace) (length : Nat) (target : Targets) :
    Except String String := do
  let trials : List Trial ← fieldAs data "trials"
  let some base := trials.find? (fun t => t.seq == length && t.variant == "base" && t.«repeat» == 1)
    | throw "missing profiled baseline"
  let point ← (← data.getObjVal? "points").getObjVal? (toString length)
  let counts : List Nat ← fieldAs (← point.getObjVal? "labels") "supervised_positions_first_16"
  unless base.measured_from_step == 6 && counts.length == 16 && base.step_times_s.length == 16
      && counts.all (· < length) do throw "unexpected throughput window or labels"
  let window := counts.drop (base.measured_from_step - 1)
  let (rows, denseBytes) ← checkTrace traces base counts "base"
  let (kept, compactBytes) ← checkTrace traces base counts "compact"
  unless rows == window.length * length && kept > 0 && kept < rows do throw "invalid projected totals"
  let dropped := rows - kept
  let fraction := dropped.toFloat / rows.toFloat
  let mut elapsedMs := 0.0
  let mut savedMs := 0.0
  unless base.profiles.map (·.step) == [2, 3, 4] do throw "unexpected profile window"
  for p in base.profiles do
    let some t := base.step_times_s[p.step - 1]? | throw "missing step time"
    unless counts[p.step - 1]? == some p.supervised && p.logit_shape == [1, length, 151936] do
      throw "profile and label counts disagree"
    elapsedMs := elapsedMs + 1000 * t
    let cost := p.forward_ms.projection + p.forward_ms.loss + p.forward_ms.metrics
    savedMs := savedMs + cost * (length - keptRows length p.supervised).toFloat / length.toFloat
  let savedBytes := denseBytes - compactBytes
  let gibDivisor := window.length * 2^30
  let meanGib := savedBytes.toFloat / gibDivisor.toFloat
  let peak := peakFlopsPerNs * 10^9
  let roof := peak.toFloat * rows.toFloat / (linearFlops rows kept).toFloat
  let forwardGain := 100 * savedMs / (elapsedMs - savedMs)
  unless roundRatio (10000*dropped) rows == target.skippedBp &&
      roundRatio (1000*rows) kept == target.rowSpeedMilli &&
      roundRatio (10000*rows) (21*dropped) == target.shareBp &&
      0 < savedMs && savedMs < elapsedMs &&
      (100*forwardGain - target.forwardGainBp.toFloat).abs < 0.5 &&
      roundRatio (1000*savedBytes) gibDivisor == target.savedMilliGiB do
    throw s!"{length}: at least one of the five reported targets changed"
  return s!"{length}: kept {kept}/{rows}; rows skipped {100*fraction}%; " ++
    s!"row-only speedup ceiling {rows.toFloat/kept.toFloat}x; " ++
    s!"scalable time share needed for 5% {100/(21*fraction)}%; " ++
    s!"mean bf16 logits saved {meanGib} GiB; profile forward-only gain {forwardGain}%; " ++
    s!"optimistic dense linear roof {roof} tokens/s"

end SupervisedHead

def main (args : List String) : IO Unit := do
  let path := args.headD "competition/experiments/supervised_head/measurements.json"
  let data ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile path))
  let tracePath := args[1]?.getD "competition/experiments/supervised_head/projection_window.json"
  let trace ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile tracePath))
  for key in ["reference_row", "model"] do
    unless (← IO.ofExcept (trace.getObjVal? key)) == (← IO.ofExcept (data.getObjVal? key)) do
      throw (IO.userError s!"{key} mismatch between the trace and original pilot")
  let trials : List SupervisedHead.OutputTrace ← IO.ofExcept (SupervisedHead.fieldAs trace "trials")
  unless trials.length == 4 do throw (IO.userError "expected a dense and compact trace for both lengths")
  for (s, t) in [(1024, ⟨1898, 1234, 2509, 30, 55⟩), (8192, ⟨2427, 1321, 1962, 51, 563⟩)] do
    IO.println (← IO.ofExcept (SupervisedHead.report data trials s t))
