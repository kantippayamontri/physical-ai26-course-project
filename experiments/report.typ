#set document(title: "Cup stacking from evaluation feedback — pilot report", author: "Kan Tippayamontri")
#set text(font: "Liberation Sans", size: 10.5pt, fill: rgb("#172e3c"))
#set page(paper: "a4", margin: (x: 22mm, top: 19mm, bottom: 22mm),
  footer: context [
    #set text(size: 8.5pt, fill: rgb("#526572"))
    Kan Tippayamontri · m1461023 #h(1fr) Pilot report · #counter(page).display()
  ])
#set par(leading: 0.5em)
#set heading(numbering: "1.")
#show heading.where(level: 1): it => block(above: 12pt, below: 4pt)[
  #text(size: 14pt, weight: "bold", fill: rgb("#155957"))[#counter(heading).display() #it.body]
]
#let baseline = csv("pilot/baseline.csv", row-type: dictionary)
#let broader = csv("pilot/broader.csv", row-type: dictionary)
#let accepted(rows) = rows.filter(r => r.collector_accept == "1")
#let total(rows, field) = rows.filter(r => r.at(field) == "1").len()
#let xmid(cup) = if cup == "blue" {8.90} else {9.10}
#let cell(rows, cup, right, high) = accepted(rows).filter(r =>
  (float(r.at(cup + "_x")) >= xmid(cup)) == right and
  (float(r.at(cup + "_y")) >= 6.48) == high).len()
#let covered(rows) = {
  let n = 0
  for cup in ("blue", "pink") {
    for right in (false, true) {
      for high in (false, true) {
        if cell(rows, cup, right, high) >= 2 { n += 1 }
      }
    }
  }
  n
}
#let counts(rows) = (
  [#rows.len()], [#accepted(rows).len()], [#total(rows,"graded_pose_seen")],
  [#total(rows,"graded_final_pose")], [#covered(rows)/8]
)
#let boxcell(n) = table.cell(fill: if n >= 2 {rgb("#c9e6db")} else {rgb("#f7e4cd")})[#n]
#let posegrid(label, rows, cup) = align(center)[
  #text(size: 9pt, weight: "bold")[#label]
  #v(2pt)
  #table(columns: (1fr,1fr), align: center, stroke: 0.45pt + white, inset: 5pt,
    boxcell(cell(rows,cup,false,true)), boxcell(cell(rows,cup,true,true)),
    boxcell(cell(rows,cup,false,false)), boxcell(cell(rows,cup,true,false)))
]

#text(size: 10pt, weight: "bold", fill: rgb("#155957"))[Physical AI · Individual course project · Working draft]
#v(4pt)
#text(size: 25pt, weight: "bold")[Cup stacking from evaluation feedback]
#v(1pt)
Kan Tippayamontri · Student ID m1461023

= Task Description

A simulated Franka arm must lift a blue cup and place it on a pink cup. The public evaluator counts a success at the first control step where the cup centres differ by at most 2 cm along each horizontal axis and the blue cup is 8–10 cm higher. The time limit is 20 seconds. This Entry Level experiment asks how broadening the initial positions of the cups affects demonstration coverage and policy success.

= Data Collection

The baseline uses the course's original cup resets. The second configuration samples the public test regions. The blue cup spans x = 8.80–9.00 m, the pink cup spans x = 9.00–9.20 m, and both span y = 6.38–6.58 m. The reset keeps the cups at least 11 cm apart. Both collectors use the same scripted grasp, transfer and release sequence, lighting ranges and instruction distribution.

Two physics-only pilot runs are complete. Seeds 1701 and 1702 generated 24 attempts per condition across eight environments. The state machine produced 100% of these attempts. Each attempt logged both cups' start positions, the collector's acceptance flag and the strict pose test. Recording with both RGB cameras is pending. The planned recording budget is 48 attempts per condition.

= Policy Training

The configured Action Chunking Transformer (ACT) takes two RGB views resized to 120 × 160 pixels and nine robot joint positions. A shared pretrained ResNet-18 extracts image features. A 3-layer encoder and 1-layer decoder use width 256, four attention heads and feed-forward width 1,024. The decoder predicts 60 eight-dimensional joint-target and gripper commands. The policy executes 24 commands before observing again.

Both conditions will use AdamW, batches of 12, 2,000 updates and seed 17. The learning rate is 0.0001, with 0.00003 for the visual backbone. The objective is L1 action error with padded targets masked. The variational encoder is disabled. A synthetic-tensor GPU check exercised forward prediction, backpropagation and action selection. Training on recorded episodes is pending.

#pagebreak()
= Experimental Results

In the physics pilot the original collector accepted #accepted(baseline).len() of #baseline.len() attempts. Broadening the reset brought more cup positions into the accepted set, although it yielded one fewer accepted attempt. “Strict ever” counts attempts that met the 2 cm and 8–10 cm thresholds at any frame. “Strict final” tests the last frame of the scripted attempt.

#v(3pt)
#table(columns: (1.4fr, 1fr, 1fr, 1fr, 1fr, 1fr), inset: 4pt, stroke: 0.4pt + rgb("#ced8db"),
  align: (left, center, center, center, center, center),
  table.header([*Pilot*],[*Attempts*],[*Accepted*],[*Strict ever*],[*Strict final*],[*Cells ≥2*]),
  [Original], ..counts(baseline), [Broader], ..counts(broader))

#v(5pt)
#grid(columns: (1fr,1fr,1fr,1fr), gutter: 6pt,
  posegrid("Original · blue", baseline, "blue"), posegrid("Original · pink", baseline, "pink"),
  posegrid("Broader · blue", broader, "blue"), posegrid("Broader · pink", broader, "pink"))
#v(2pt)
#text(size: 9pt)[*Figure 1.* Accepted pilot starts per object and grid cell. x increases to the right and y upwards. Each square spans 0.10 × 0.10 m. Green cells meet the two-start requirement. Each accepted attempt contributes one start for each cup.]

The two-start requirement was set before measuring the pilot. It distinguishes a repeated start region from a single observation. The original blue starts concentrated in the upper-right cell. Under the wider reset, the upper-left blue cell still had just one accepted start. Each grid describes one cup. Assessing particular blue–pink arrangements would require counting joint starts.

Each trained policy is scheduled for 24 public trials at seed 42. The recorder, verifier and public evaluator will produce the graded evidence. Demonstration viewer images, training loss curves, policy success rates within and beyond coverage, and rollout images are pending.

= Discussion

The original pilot reached the strict pose in 20 attempts but ended there in only 16. A final-position test can miss a transient stack. The pilot also showed that increasing the range of starts can improve coverage without increasing the number of accepted demonstrations. Different collection seeds and a small sample limit what can be attributed to the changed ranges. The on-policy trials will test whether the broader demonstrations improve control.

= Work Distribution

Kan Tippayamontri is the sole student, with 100% of student responsibility for the experiment, evaluation and report. Codex assisted with implementation, local execution and drafting.

= Resources

#text(size: 9.5pt)[Course simulator and evaluator. #link("https://github.com/HCIS-Lab/physical-ai26-course-project/tree/c167fd01ba2182773e3c1ebc9c0231b60b691536")[HCIS Lab, pinned source]. #linebreak()
Policy architecture. #link("https://arxiv.org/abs/2304.13705")[Zhao et al., Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware]. #linebreak()
Local evidence is stored in `experiments/pilot/`. Dataset, checkpoint and student repository links are pending.]
