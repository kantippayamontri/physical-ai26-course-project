#set document(title: "Learning to stack cups from evaluation feedback", author: "Kan Tippayamontri")
#set page(paper: "a4", margin: (left: 19mm, right: 19mm, top: 17mm, bottom: 19mm),
  footer: context [
    #set text(size: 8.5pt, fill: rgb("#516672"))
    Kan Tippayamontri · m1461023 #h(1fr) Cup Stacking · #counter(page).display()
  ])
#set text(font: "Liberation Sans", size: 10.5pt, fill: rgb("#192e38"))
#set par(leading: 0.52em)
#set heading(numbering: "1.")
#show heading.where(level: 1): it => block(above: 13pt, below: 5pt)[
  #text(size: 16pt, weight: "bold", fill: rgb("#145856"))[#counter(heading).display() #it.body]
]
#set table(stroke: 0.45pt + rgb("#ced7d8"), inset: (x: 5pt, y: 5pt))
#let cap(body) = block(above: 3pt, below: 8pt, text(size: 9pt, fill: rgb("#384f5a"), body))
#let sub(body) = block(above: 8pt, below: 2pt, text(size: 11pt, weight: "bold", body))
#let progress = sys.inputs.at("progress", default: "false") == "true"
#let first-part(run) = progress and run == "broader"
#let evid(run, file) = "/outputs/evidence/" + run + "/" + file
#let meta(run) = json(if first-part(run) { "/outputs/collection-parts/seed1702/meta/info.json" } else { "/datasets/m1461023/cup-" + run + "/meta/info.json" })
#let quality(run) = csv(if first-part(run) { "/outputs/collection-parts/seed1702-quality.csv" } else { evid(run, "demo-quality.csv") }, row-type: dictionary)
#let checked(run) = json(if first-part(run) { "/outputs/collection-parts/seed1702-verify.json" } else { evid(run, "verify.json") }).checks.first()
#let comparison(run) = json(evid(run, "compare.json")).comparisons.first()
#let covered(run) = checked(run).axes.first().coverage.map(obj => obj.counts.flatten().filter(n => n >= obj.min_episodes_per_cell).len()).sum()
#let cell-counts(run, name) = {
  let counts = checked(run).axes.first().coverage.find(o => o.object_name == name).counts
  counts.map(row => row.map(str).join(", ")).join(" / ")
}
#let strict(run, field) = quality(run).filter(r => r.at(field) == "1").len()
#let data-row(run, label) = (
  [#label], [#if first-part(run) [33] else [48]], [#meta(run).total_episodes], [#meta(run).total_frames],
  [#strict(run, "graded_pose_seen")], [#strict(run, "graded_final_pose")],
)
#let rate(n, d) = if d == 0 { [— (0 trials)] } else { [#n/#d #h(2pt) (#calc.round(100 * n / d, digits: 1)%)] }
#let eval-row(run, label) = {
  let c = comparison(run)
  ([#label], rate(c.successes, c.runs), rate(c.successes_in_distribution, c.runs_in_distribution),
   rate(c.successes - c.successes_in_distribution, c.runs - c.runs_in_distribution))
}
#let cover-figure(run, cup) = image((if first-part(run) { "/outputs/collection-parts/stores/seed1702" } else { "/stores/cup-" + run }) + "/figures/object_pose__" + cup + "_cup.png", width: 100%)
#let example(run, file) = image(evid(run, "snapshots/" + file + ".png"), width: 100%)
#let revisions = json(if progress { "/outputs/evidence/revisions-progress.json" } else { "/outputs/evidence/revisions.json" })

#text(size: 10pt, weight: "bold", fill: rgb("#145856"))[Physical AI · Entry Level · Individual project]
#v(3pt)
#text(size: 27pt, weight: "bold")[Learning to stack cups from evaluation feedback]
#v(3pt)
Kan Tippayamontri · Student ID m1461023
#if progress [#linebreak() #text(size: 9.5pt, fill: rgb("#8b421f"))[Progress report · measured results through 4 December 2026. Broader-policy evaluation is pending GPU recovery.]]

= Task Description

A Franka arm must pick up a blue cup and place it on top of a pink cup in the course kitchen scene. Success requires the cup centres to be within 2 cm along each horizontal axis and the blue cup’s centre to be 8–10 cm higher. The public evaluator stops at the first qualifying control step or at the 20-second timeout.

The experiment asks whether spreading demonstrations across the public starting positions improves control. The design compares two cup-reset distributions with the same ACT architecture, training budgets and public evaluation protocol.

= Data Collection

The course state machine takes the arm through approach, descent, grasp, lift, transfer, release and retreat. The original reset puts the blue cup at (8.95, 6.52) m with ±0.05 m offsets and the pink cup at (9.07, 6.43) m with offsets of +0.02 to +0.05 m on both axes. The second reset samples each cup’s full public region. Both retain the 11 cm minimum separation, lighting ranges, instruction sampling, robot and controller.

#table(columns: (1.35fr, 0.9fr, 1.1fr, 1fr, 1.1fr, 1.1fr),
  table.header([*Collection*], [*Completed attempts*], [*Saved*], [*Frames*], [*Strict ever*], [*Strict final*]),
  ..data-row("baseline", "Original"), ..data-row("broader", "Broader"))
#cap[*Table 1.* Saved LeRobot v3 demonstrations. The last two columns apply the public stacking thresholds to the saved frames. The state machine supplied 100% of episodes. Keyboard teleoperation and additional collection methods each supplied 0%.]

Both cameras recorded 640 × 480 RGB images. The dataset stores a frame at every 60 Hz control step and the sensors update at 30 Hz. Joint positions, actions and object positions share the frame index. The original collection used seed 1701. The broader recorder completed 33 attempts at seed 1702. An additional three-environment batch was interrupted by a GPU driver timeout and contributed no saved episodes. #if not progress [The remaining 15 completed attempts used seed 1703.]

#grid(columns: (1fr, 1fr, 1fr), gutter: 4pt,
  image(evid("baseline", "demo-start.png"), width: 100%),
  image(evid("baseline", "demo-lift.png"), width: 100%),
  image(evid("baseline", "demo-end.png"), width: 100%))
#cap[*Figure 1.* First saved original demonstration. Left to right, the front camera at the start, the wrist camera halfway through the trajectory and the front camera at the last recorded frame.]

#pagebreak()
#image(evid("baseline", "viewer.png"), width: 100%)
#cap[*Figure 2.* The supplied local LeRobot visualizer displays the recorded cameras and per-frame joint and action traces for original episode 0.]

= Policy Training

Each policy predicts seven absolute arm joint targets in radians and a gripper command. A shared ImageNet-pretrained ResNet-18 processes the front and wrist images, each resized bilinearly to 120 × 160 pixels. The Transformer also receives nine joint positions. Object coordinates are available for verification. ACT receives only the images and robot state and ignores the instruction text.

#table(columns: (1.25fr, 2.45fr),
  [*Architecture*], [Width 256, four attention heads, feed-forward width 1,024, three encoder layers, one decoder layer, dropout 0.1.],
  [*Sequence*], [One observation predicts 60 actions. The controller executes 24 before requesting another chunk.],
  [*Objective*], [Deterministic behavior cloning with masked L1 loss on normalized actions. The variational encoder is disabled.],
  [*Optimization*], [AdamW, batch size 12, seed 17. Learning rates are 0.0001 for the Transformer and 0.00003 for the backbone. Weight decay is 0.0001.])

RGB channels use ImageNet normalization. State and action normalization use the respective training dataset. The original model first trained for 2,000 updates. Timeouts, including trials inside the grid coverage, motivated continuing from the saved model and AdamW state to 10,000 updates. #if not progress [The broader dataset received identical training budgets.] The 60-step horizon spans one second of the demonstration. Executing 24 steps allows a new camera observation every 0.4 simulated seconds.

#pagebreak()
= Experimental Results

#sub[Object-pose coverage and the second collection]
The specification divides each public cup-start region into a two-by-two grid. Blue spans x = 8.80–9.00 m and pink spans x = 9.00–9.20 m. Both share y = 6.38–6.58 m. Each cell is 0.10 × 0.10 m and needs at least two different saved episodes. This threshold requires repeated observations in each region while remaining measurable with a small dataset. The verifier counts the initial pose of each cup separately.

#grid(columns: (1fr, 1fr), gutter: 5pt,
  align(center)[*Original collection*], align(center)[*Broader collection*],
  cover-figure("baseline", "blue"), cover-figure("broader", "blue"),
  cover-figure("baseline", "pink"), cover-figure("broader", "pink"))
#cap[*Figure 3.* Course-verifier heatmaps of the recorded cup starts. The original data meet the threshold in #covered("baseline")/8 object cells and the broader data in #covered("broader")/8.]

#table(columns: (1fr, 1fr, 1fr),
  table.header([*Saved starts*], [*Original*], [*Broader*]),
  [Blue cup], [#cell-counts("baseline", "blue_cup")], [#cell-counts("broader", "blue_cup")],
  [Pink cup], [#cell-counts("baseline", "pink_cup")], [#cell-counts("broader", "pink_cup")])
#cap[Counts list low and high x for the lower y row, then the upper y row. A slash separates the rows.]

The original camera dataset put 36 of 37 blue starts in the upper-right cell. Two blue cells were empty and one held a single start. Pink passed all four cells, although its 37 starts spanned only 2.8 cm in x and 3.0 cm in y and crossed the grid midlines. A cell can pass even when its examples occupy only a small corner.

An earlier camera-free pilot had met the two-start threshold in 3/8 original cells and 7/8 broader cells across 24 scripted attempts per condition. The missing blue positions in the recorded baseline and the tight pink cluster motivated widening both resets in the second camera collection. Figure 3 shows coverage after the controller’s success filter.

#pagebreak()
#sub[Training loss and public rollouts]
#image(if progress { "/outputs/evidence/training-loss-progress.png" } else { "/outputs/evidence/training-loss.png" }, width: 100%)
#cap[*Figure 4.* Each point is the mean training loss that LeRobot logged over 25 optimizer updates. The vertical line marks the first evaluated checkpoint. Each dataset has its own state and action normalization.]

Each evaluated checkpoint ran 24 trials using the public evaluator, seed 42, three parallel environments and its 20-second timeout. “Inside” requires both starting cups to lie in cells meeting the respective dataset’s threshold. Every other completed trial is “beyond.” The table reports successes over attempted trials. An empty group has an undefined rate.

#table(columns: (1.12fr, 1.15fr, 1.15fr, 1.15fr),
  table.header([*Policy*], [*All public trials*], [*Inside coverage*], [*Beyond coverage*]),
  ..eval-row("baseline", "Original · 2k"), ..(if progress { () } else { eval-row("broader", "Broader · 2k") }),
  ..eval-row("baseline-10k", "Original · 10k"), ..(if progress { () } else { eval-row("broader-10k", "Broader · 10k") }))
#cap[*Table 2.* Public rollout outcomes from the course comparator. Coverage is defined relative to the individual training dataset.]

Original training loss averaged 0.696 over the first 25 updates, 0.086 over the window ending at 2,000, and 0.045 over the window ending at 10,000. Those checkpoints saw the equivalent of 1.09 and 5.45 passes through the saved frames. All 24 starts, lighting settings and task texts matched across the two original evaluations. Neither checkpoint completed a stack on any of those starts. #if progress [The broader first part covers 6/8 cells. Two blue starts fall outside the stated verification rectangle, its upper-left cell has one start and the lower-left pink cell is empty. The effect on policy success remains unmeasured.]

#pagebreak()
#sub[Observed rollout behavior]

#grid(columns: (1fr, 1fr, 1fr), gutter: 4pt,
  example("baseline", "trial-000-step-0000-front"),
  example("baseline", "trial-000-step-0360-wrist"),
  example("baseline", "trial-000-last-observed-front"))
#cap[*Figure 5.* Original ACT, public trial 0. The front camera shows the starting scene, the wrist camera at six seconds shows the blue cup off-centre beside the fingers, and the final front observation shows the cups still separate. The trial timed out.]

The first three baseline trials all started with the blue cup in the lower-right cell, which had one training demonstration. All three timed out. These early rollout results and the verified baseline gaps informed the second collection while the rest of the baseline evaluation continued.

#if progress [
  #grid(columns: (1fr, 1fr, 1fr), gutter: 4pt,
    example("baseline-10k", "trial-000-step-0000-wrist"),
    example("baseline-10k", "trial-000-step-0120-wrist"),
    example("baseline-10k", "trial-000-last-observed-front"))
  #cap[*Figure 6.* The 10,000-update model on the same start. The opening wrist view faces the wall, the two-second wrist view shows the working area and the last front image shows the result before timeout.]
]

#pagebreak()
= Discussion

The original pink starts illustrate a limitation of the occupancy test. A tightly clustered cloud can meet a two-by-two grid threshold simply by crossing both midlines. The blue heatmap, in contrast, revealed a pickup region the controller had almost never visited. Both the spatial spread within each cell and the combinations of pick and place positions matter for a robot that must complete the whole trajectory.

At the policy’s input resolution, the coloured regions of the blue and pink cups in Figure 1’s opening front image are only about five and four pixels wide. The wrist camera supplies a closer view during pickup, but the target can already be off-centre by then, as in Figure 5. A tighter front-camera crop or a higher-resolution input would be a direct test of whether small image errors limit grasp alignment.

Both collectors used lamp intensities from 4,500 to 5,500 and colour temperatures from 5,300 to 5,900 K. Public trials draw from 2,500–8,000 and 3,000–6,500 K. Even a trial inside both position grids can therefore present a different image. A larger study could independently vary lighting and cup positions and repeat training with additional seeds. The public results here use 24 trials per evaluated policy.

= Work Distribution

Kan Tippayamontri (m1461023) is the sole student contributor and holds 100% of the student responsibility for task selection, collection, verification, training, evaluation, interpretation and submission. Codex assisted with implementation, execution of the local experiments and report drafting.

= Resources

Experiment source revision on the local branch `entry/cup-stacking` is
#text(font: "DejaVu Sans Mono", size: 8pt)[8be47554c89eeec62c827207b690f9e125ae8d9a].

The experiment used Isaac Sim 5.1.0, Isaac Lab v2.3.2, LeRobot 0.4.4 and a GeForce RTX 4090 with Linux driver 580.196.07. Collection and evaluation use the supplied simulator. The public evaluator file is `eval/cup_stacking_eval.py`, with SHA-256
#text(font: "DejaVu Sans Mono", size: 7pt)[5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf].

#let revrow(key, name) = ([#name], text(font: "DejaVu Sans Mono", size: 8pt, revisions.at(key).revision))
#table(columns: (1.05fr, 2.05fr),
  table.header([*Local artifact*], [*Local Git commit*]),
  ..revrow("baseline-dataset", "Original dataset"), ..revrow(if progress { "broader-first-dataset" } else { "broader-dataset" }, if progress { "Broader first part" } else { "Broader dataset" }),
  ..revrow("baseline-act", "Original ACT · 2k"), ..(if progress { () } else { revrow("broader-act", "Broader ACT · 2k") }),
  ..revrow("baseline-10k-act", "Original ACT · 10k"), ..(if progress { () } else { revrow("broader-10k-act", "Broader ACT · 10k") }))
#cap[*Table 3.* Clonable repositories are in `outputs/revisions/`. The source checkout contains run instructions in `experiments/README.md`. Public GitHub and Hugging Face artifact links are pending publication.]

Course framework and verifier. #link("https://github.com/HCIS-Lab/physical-ai26-course-project/tree/c167fd01ba2182773e3c1ebc9c0231b60b691536")[HCIS Lab, pinned course source]. #linebreak()
Policy method. #link("https://arxiv.org/abs/2304.13705")[Zhao et al. (2023), Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware].
