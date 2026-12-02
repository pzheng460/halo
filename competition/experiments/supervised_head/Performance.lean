import Lean

/-! Qwen3 LoRA, batch size one. Check with Lean 4.35.0, using only its distribution.
From the repository root, run
    lean --run competition/experiments/supervised_head/Performance.lean
The theorems use natural numbers for counts and ticks (the tick unit is arbitrary).
Only the report at the end uses floating point to print profile-based scenarios. -/

namespace SupervisedHead

/-- The probe keeps a final, ignored logit for the label shift. An empty target mask
    takes the original dense path. A valid sequence has at most length - 1 targets. -/
def keptRows (length targets : Nat) : Nat := if targets = 0 then length else targets + 1

theorem keptRows_le (length targets : Nat) (h : targets < length) :
    keptRows length targets ≤ length := by
  unfold keptRows
  split <;> omega

def logitBytes (rows vocab elementBytes : Nat) : Nat := rows * (vocab * elementBytes)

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
  deriving FromJson

def fieldAs [FromJson α] (j : Json) (key : String) : Except String α := do
  fromJson? (← j.getObjVal? key)

def report (data : Json) (length expectedRows expectedKept : Nat) : Except String String := do
  let trials : List Trial ← fieldAs data "trials"
  let some base := trials.find? (fun t => t.seq == length && t.variant == "base" && t.«repeat» == 1)
    | throw "missing profiled baseline"
  let point ← (← data.getObjVal? "points").getObjVal? (toString length)
  let counts : List Nat ← fieldAs (← point.getObjVal? "labels") "supervised_positions_first_16"
  unless base.measured_from_step == 6 && counts.length == 16 && base.step_times_s.length == 16
      && counts.all (· < length) do throw "unexpected throughput window or labels"
  let window := counts.drop (base.measured_from_step - 1)
  let rows := window.length * length
  let kept := (window.map (keptRows length)).sum
  unless rows == expectedRows && kept == expectedKept do throw "projected-row counts changed"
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
  let meanGib := (logitBytes dropped 151936 2).toFloat / (window.length * 2^30 : Nat).toFloat
  let peak := peakFlopsPerNs * 10^9
  let roof := peak.toFloat * rows.toFloat / (linearFlops rows kept).toFloat
  let forwardGain := 100 * savedMs / (elapsedMs - savedMs)
  return s!"{length}: kept {kept}/{rows}; rows skipped {100*fraction}%; " ++
    s!"row-only speedup ceiling {rows.toFloat/kept.toFloat}x; " ++
    s!"scalable time share needed for 5% {100/(21*fraction)}%; " ++
    s!"mean bf16 logits saved {meanGib} GiB; profile forward-only gain {forwardGain}%; " ++
    s!"optimistic dense linear roof {roof} tokens/s"

end SupervisedHead

def main (args : List String) : IO Unit := do
  let path := args.headD "competition/experiments/supervised_head/measurements.json"
  let data ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile path))
  for (s, n, k) in [(1024, 11264, 9126), (8192, 90112, 68239)] do
    IO.println (← IO.ofExcept (SupervisedHead.report data s n k))
