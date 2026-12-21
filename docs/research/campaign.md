# Physical reasoning experiments

The [20 core task checks](trials/core20-001/) cover the default cameras and compare scripted trajectories at two physics steps. The experiments below test additional skills and control interfaces.

The [difficulty audit](difficulty-review.md) found that every one of 318 submitted level-3 joint vectors in the earlier Panda runs matched a supplied IK option. A fixed sequence solved all 24 Pallet Cycle color orders. A high score there provides limited evidence of motor planning. Keep those baselines intact and report new control conditions separately.

## Domino Fork

The [contact audit](trials/domino-001/physics.md) traced the largest overlap in the 20-task review to a falling domino striking the table. The experimental `impact-v1` profile reduced maximum overlap from 1.437 to 0.405 mm across 24 scripted runs per condition. A [front camera](trials/domino-001/optics.md) exposed more tilted tiles under the palm. In the [direct joint trials](trials/domino-001/), Astra's twelve commands on Cycles seed 2 toppled 13 of the 18 requested dominoes at the scored step. Those same commands toppled all 18 and passed on both finest replays. The original failure remains in the score.

An [independent controller](trials/domino-001/shortcut.md) solved all 16 selected boards at two step sizes by reading three pairs of color patches and replaying calibrated joint paths. The current task tests motion control, but a successful run alone tells us little about an agent's ability to predict a cascade.

## Scale Transfer

The [twelfth paired experiment](../../tasks/lab/#scale-transfer) gives the agent seven Panda joints, a jaw aperture and a duration. The only built-in IK solve sets up the starting pose. After that, a test lift, transport, pitched approach, release and withdrawal are all the policy's responsibility. The two RGB views show a reference weight and the sloped landing surface. The actual cube and beam coordinates are withheld.

On the first centered pair, [Astra](trials/scale-transfer-astra-001/) sent 13 and 14 direct joint commands in six and seven decisions. The cube centers settled 198.90 and 119.64 mm along the beam. The measured release gaps were 2.91 and 1.04 mm. Both held level for 600 ms. All 26 request images were checked against the saved PNGs. This is a feasibility result on a single reference mark.

[Replaying the frozen commands](trials/scale-transfer-astra-001/dynamics.json) at 0.5 ms preserved both successes. Moving either trajectory to the opposite load caused the fingers to touch the cube again at both 1 and 0.5 ms. A later [offset trial](trials/scale-transfer-audit-001/offset-timeout.json) timed out on a model request at seed 16 and remains unscored.

| Level 3 controller and condition | Solved | Complete groups |
| --- | ---: | ---: |
| [Visual reference and lifted load](trials/scale-transfer-rgb-001/), all centered cases | 16/16 | 8/8 pairs |
| [Same controller with Cycles](trials/scale-transfer-cycles-001/), 240 mm | 2/2 | 1/1 pair |
| [Always assume 120 g](trials/scale-transfer-noload-001/), 240 and 156 mm | 2/4 | 0/2 pairs |
| [Always assume 240 mm](trials/scale-transfer-fixed-001/), 240 and 156 mm | 2/4 | 1/2 pairs |
| [Ignore the offset](trials/scale-transfer-centered-001/), 240 mm | 0/4 | 0/1 quartet |
| [Compare pad forces during lift](trials/scale-transfer-offset-001/), 240 and 156 mm | 8/8 | 2/2 quartets |
| [Measure pitch moment](trials/scale-transfer-moment-001/), 240 mm | 4/4 | 1/1 quartet |
| [Astra with pad forces](trials/scale-transfer-offset-astra-002/), seeds 16–19 on retry | 2/4 | 0/1 quartet |
| [Astra with pad forces and pitch moment](trials/scale-transfer-moment-astra-001/), seeds 48–51 | 1/4 | 0/1 quartet |

Both failed placements in the retry loaded the beam before the fingers released. With the moment sensor the three failures were early loading, an arm collision and an overload. The eight episodes replayed and all 96 request images matched their hashes. A single run on each quartet cannot establish whether the additional sensor helped.

**Why vary the contents?** A 200 g cube needs a centered placement at 120 mm against a 100 g reference at 240 mm. Moving its center of mass by 7 mm changes the geometric placement to 113 or 127 mm in the initial orientation. A [separate dynamics check](trials/scale-transfer-audit-001/scale-transfer-com.json) found that a difference of just 0.1 N early in the lift could distinguish two cases with identical rounded readings at the later hold. That cue worked on 35 of 36 perturbed grips. Pitch sign worked on all 36. Neither result proves that tactile sensing is necessary. Servo deflection can also reveal a load.

**A valid alternate solution** emerged during independent review. A [quarter turn of the cube](trials/scale-transfer-audit-001/scale-quarter-turn.json) moved the offset across the beam width and canceled its effect on the lever arm. Each frozen command list also [passed the opposite offset](trials/scale-transfer-audit-001/yaw-cross.json) on seeds 18 and 19. These are two light-cube cases at one mark. The scorer allows this strategy.

**Contact review** found a reachable 3.02 mm overlap with a decorative needle and no reaction force. Enabling the pointer, dial, post and ballast contacts stopped the same four commands at the arrowhead. The [mechanics audit](trials/scale-transfer-audit-001/mechanics.json) also rejected seven apparently stable placements supported by the rail. All 16 centered cases passed using known loads. Four extreme cases passed again after halving the step to 0.5 ms. Ground-truth calibration trajectories are separate from policy scores.

**Optical review** matched the reset pixels within all eight MuJoCo pairs. The [independent image check](trials/scale-transfer-audit-001/optical-audit.json) tracked 1.61–1.91 pixels of visible motion over the last millimeter of descent. Free flight took only 7–10 ms in these runs. Diagnostic captures at separation and landing were withheld from the controller. A single policy frame cannot establish contact. These tests use no real robot measurements or photographs.

```bash
reasoning-bench replay docs/research/trials/scale-transfer-astra-001
python -m tools.check_scale_optics docs/research/trials/scale-transfer-rgb-001
```

### Two-axis balance

The [Gimbal condition](../../tasks/lab/#gimbal) tests a weakness in the pitch-only version. A quarter turn can move the imbalance onto the other axis. Here the deck rolls too. The 200 g load permits about 1.4 mm of sideways error near equilibrium. A controller must hold pitch within 1.5° and roll within 0.75° together for 600 ms at level 3.

| Controller on seeds 80–87 | Solved | Complete groups |
| --- | ---: | ---: |
| [Turn the wrist 30° and back](trials/gimbal-probe-001/) | 8/8 | 1/1 |
| [Keep it still for the same time](trials/gimbal-still-001/) | 6/8 | 0/1 |
| [Reverse the lateral correction](trials/gimbal-audit-001/gimbal-results.json) | 4/8 | 0/1 |
| [Astra using named Panda joints](trials/gimbal-astra-001/) | 3/8 | 0/1 |

[Astra's 46 decisions](trials/gimbal-astra-001/end-camera.json) used 138 verified images. Two attempts overloaded the gripper, two touched the cube again and one used an invalid support. All eight outcomes repeated with a [halved integration step](trials/gimbal-astra-001/dynamics.json). On each successful attempt, reversing only the hidden offset made the frozen commands fail at both steps.

The [independent controller sweep](trials/gimbal-audit-001/gimbal-results.json) solved 64/64 placements in 21 commands each. It used the top image to identify the reference mark and the hand moment to identify the offset. [All eight checked command sequences](trials/gimbal-audit-001/cli-audit.json) matched the full CLI. Across 16 lateral pairs the rounded numeric inputs were identical through the seventh command. Turning the wrist produced opposite signs.

**A camera shortcut remains.** The cube rolls slightly in the grasp. A threshold on row 369 of the top camera, calibrated on the first group, allowed a controller to skip the wrist turn and solve seeds 136–143. Moving the sample one row in either direction cut lateral sign accuracy from 32/32 to 16/32. This result depends on the camera and grip. It rules out claiming that this task requires a particular probing motion.

**Mechanical review.** An early shaft penetrated the mat by 2.58 mm. The [revised cradle](trials/gimbal-audit-001/mechanics.json) cleared the rear rail by at least 0.539 mm across 3,256 nominal poses. At the two extreme reference marks, all 16 known-load placements passed at both 1 and 0.5 ms. All 16 deliberately incorrect lateral placements failed. The bearing bores remain idealized. Compliant stops allowed transient roll up to 5.073°.

**Image review.** A [calibrated reader](../../tools/check_gimbal_optics.py) recovered pitch and roll from the end stripe in [178 MuJoCo and Cycles captures](trials/gimbal-audit-001/optical-audit.json). Maximum errors were 0.011° and 0.108° respectively. It also read 168 saved end views per controller with and [without the wrist turn](trials/gimbal-audit-001/optical-still.json). A single frame cannot verify speed, contact or dwell time. These checks cover simulation only.

### Panda hand contact

The [20-task audit](trials/core20-001/) includes a separate palm comparison on the 17 core tasks that default to the Panda. On Index Wheel, the closed fingers could catch the crank on the way up. A [2 mm outward component during the lift](trials/core20-001/index-wheel.md) eliminated all 12 late catches across the 24 matched pairs of joint paths. The original and revised trajectories both solved every case.

The [palm audit](trials/palm-001/) found that the stock collider could hit the Scale Transfer dial while the visible hand was still over 6 mm away. The optional `--palm-profile segmented-v1` fits 34 convex pieces to the housing. The 95th percentile of early contact fell from 10.56 to 0.77 mm on 640 probes. In [frozen replays](trials/palm-001/replays.json), all 20 previous successes held at both time steps. One collision disappeared on seed 210, which still failed because the hand never released the load.

On [two Index Wheel cases](trials/core20-001/index-wheel.md#can-an-agent-plan-the-motion), Astra issued rated joint commands without the waypoint library. It solved the clockwise case within 0.17° and pressed into the disc in the counterclockwise case. All four replay resolutions retained these outcomes.

### Planar offsets

Moving a hidden weight along both axes makes it possible to test whether a policy can estimate *how far* to compensate. In [Planar](../../tasks/lab/#planar), the reference mark and the camera mount can each recur with new loads. All three MuJoCo images match at reset within each group of eight tested. Each trial permits one placement. The policy sees three cameras, joint feedback, pad loads and the moment around world Y. It must send the seven joint angles, aperture and duration itself.

| Level 3 placement in MuJoCo | Solved | Complete groups |
| --- | ---: | ---: |
| [Calibrate the camera and weigh at two angles](trials/planar-probe-002/), seeds 144–151 and 208–215 | 16/16 | 2/2 |
| [Same controller on new offsets](trials/planar-fresh-001/), seeds 272–279 | 8/8 | 1/1 |
| [Keep only the signs of both offsets](trials/planar-signs-001/), seeds 144–151 | 2/8 | 0/1 |
| [Assume the original mount](trials/planar-fixed-001/) on the second mount, seeds 208–215 | 0/8 | 0/1 |

**Isolate the two components.** Replaying the successful commands from seed 144 with the camera moved (208) gave identical physics. Changing only the Y offset (146) took roll to −5°. Changing only X (149) left pitch at 2.30°. Both failed. The [independent control sweep](trials/planar-audit-001/control.json) supplied the reference mark. Two moment readings solved 64/64. Keeping just the first reading solved 0/16, keeping just the second solved 2/16. All 32 lateral pairs had the same moment before the turn and opposite signs afterwards. Other numeric readings already differed in 10 of those pairs.

**Mechanical check.** The [independent audit](trials/planar-audit-001/mechanics.json) reconstructed each body's inertia from four solid sections. It checked the gravitational torque at 576 poses and repeated 16 transfers at 0.5 ms. Those 16 passed at both steps. All 16 reversed lateral corrections failed. At 200 g the static roll tolerance corresponds to about 0.84 mm. Bearing clearances, grip compliance and camera appearance still need physical measurements.

**Why wait six seconds?** In [two near misses](trials/planar-audit-001/boundary.json) the beam passed the first 600 ms hold, then drifted outside tolerance without another action. In one case this took only 196 ms. The Planar scorer checks the last 600 ms instead. Both near misses failed at both 1 and 0.5 ms. A [long withdrawal](trials/planar-audit-001/deadline.json) also exposed a timing bug. The scorer now stops the simulation exactly six seconds after landing, even during a command or a settling pause. Earlier conditions keep their original grading.

The [unscored MuJoCo pilot](trials/planar-audit-001/astra-pilot.json) started before the instructions changed. Astra completed four placements, collided twice, overloaded the gripper once and used the wrong support once. We checked all 144 images and replayed the commands under the final rule at 1 and 0.5 ms. Both replays preserved the eight outcomes. The pilot stays separate because the model saw the earlier timing rule.

**Astra with Cycles.** On [seeds 208–215](trials/planar-astra-cycles-001/) Astra solved all four 120 g placements and none at 200 g. This earns zero complete groups. It issued named joint commands over 51 decisions. We verified all 153 images, including this [side view just before withdrawal](trials/planar-astra-cycles-001/scale-transfer-0212/observation-15-1.png). After two request timeouts, on seeds 209 and 212, we restarted those episodes from reset. The [collection log](trials/planar-astra-cycles-001/collection.json) records both interruptions separately. We kept the first completed episode for every seed, including all physical failures.

The [contact traces](trials/planar-astra-cycles-001/contacts.json) show the hand hitting the top right of the dial housing on all four heavy transfers. At 1 ms the combined force on the hand triggered the overload limit three times. One trial stopped for arm collision. [Halving the step](trials/planar-astra-cycles-001/dynamics.json) preserved all eight verdicts. The same contact on seed 208 was classified as arm collision at 0.5 ms. Replaying each successful command sequence with just X or just Y changed left the beam unbalanced in all eight swaps at both steps. These results cover one reference mark and one camera mount.

The [Cycles reset check](trials/planar-astra-cycles-001/reset.json) found identical wide and side images. The end view varied by one intensity level at 31 of 262,144 pixels. Both versions appeared on the same load in separate runs of seed 208. The [end-camera reader](trials/planar-astra-cycles-001/end-camera.json) recovered roll to within 0.038° across the 51 requests. This measures consistency with the simulator.

**New offsets with the segmented palm.** On [seeds 464–471](trials/palm-astra-001/), Astra solved three 120 g placements and [one 200 g placement](trials/palm-astra-001/scale-transfer-0466/observation-10-1.png) using direct joint commands and Cycles. Two attempts overloaded the hand, one struck the rig and one [touched the cube again](trials/palm-astra-001/scale-transfer-0470/observation-13-1.png) after release. Four successes out of eight earn zero complete groups. The offsets differ from seeds 208–215, so the change in heavy placements cannot be attributed to the palm alone.

We verified all 159 request images and replayed all eight episodes. The [reset check](trials/palm-astra-001/reset.json) found identical wide and side views. In the end view 32 pixels varied by one intensity level, including two renders of seed 465. The [end-camera reader](trials/palm-astra-001/end-camera.json) recovered roll to within 0.073° across 53 requests. The [scripted probing controller](trials/palm-probe-001/) solved all eight loads with MuJoCo images and [both loads tested with Cycles](trials/palm-cycles-001/). The latter sample omits six loads and earns no group credit.

[Frozen joint commands](trials/palm-astra-001/dynamics.json) retained all eight outcomes at 1 and 0.5 ms. For each of the four successful sequences, changing only X or only Y of the hidden center of mass left the beam unbalanced. All eight swaps failed at both steps. This establishes that those paths were sensitive to both offsets. It does not show how the agent selected the path.

**A memorization check.** With known mass and reference position, a table of moments at a single 65° turn predicted a placement inside the static limits for all 64 calibration loads. It managed only 15/64 on seeds 272–335, with no complete groups. Two perpendicular moment measurements predicted 64/64 inside tolerance on those fresh loads. These [static calculations](trials/planar-audit-001/lookup.json) omit grasp motion and slip. Reproduce them with `python -m tools.check_planar_lookup`.

**Camera check.** A [separate reader](trials/planar-audit-001/optical-audit.json) located both brass plugs, distinguishing both mounts and all eight marks in 128 MuJoCo and 18 Cycles reset images. The former single-row visual cue classified the lateral sign correctly in only 64/128 lifts. Fitting a new threshold for each mount recovered 56/64 signs on held-out marks. Moving the sample up by one pixel reduced that to 32/64. This is a visible response to lifting. It does not establish that the wrist turn is necessary.

**Does the image cue survive a 1 mm camera shift?** The [optical controller](../../tools/check_planar_shortcut.py) skips the wrist turn. It takes one moment reading and matches the lifted cube to 40 calibrated images to estimate the lateral offset. Raising the wide camera by 1 mm left reference recognition intact but reduced successful placements from 32 to six. All 26 failures reached the six-second deadline out of balance. The wrist controller used the same reference reader and took a second moment reading after turning the cube. Its results stayed the same.

| [Matched MuJoCo placements](trials/planar-audit-001/height.json) | Correct reference | Y estimate within 1 mm | Solved | Complete groups |
| --- | ---: | ---: | ---: | ---: |
| Image matching, nominal camera | 32/32 | 32/32 | 32/32 | 4/4 |
| Image matching, camera 1 mm higher | 32/32 | 4/32 | 6/32 | 0/4 |
| Wrist turn, nominal camera | 32/32 | 32/32 | 32/32 | 4/4 |
| Wrist turn, camera 1 mm higher | 32/32 | 32/32 | 32/32 | 4/4 |

This tests sensitivity to one camera displacement with fixed calibration. The [end-view reader](trials/planar-audit-001/end-camera.json) separately checked 336 actual policy frames against their hashes. Its maximum roll error was 0.045°.

```bash
for controller in optical wrist; do
  for height in 0 1; do
    python -m tools.check_planar_shortcut --controller "$controller" \
      --height-mm "$height" --out "runs/$controller-$height.json"
  done
done
```

The [two Cycles controller runs](trials/planar-cycles-002/) reproduced the MuJoCo camera trajectories on seeds 144 and 208, including the same seven-joint targets, contact histories and terminal holds. Both passed individually. Neither camera group is complete, so they earn no group credit. The [42 end views](trials/planar-audit-001/end-cycles.json) yielded a maximum roll error of 0.078°. The brushed finish and reflected strip light are rendered with the moving weights. No surface or lighting parameter depends on the hidden mass.

## Balance through the policy camera

The new [scale camera condition](../../tasks/balance/#reading-the-scale-from-images) removes the numeric needle trace and all arm telemetry. In the original condition, probing each cube at 110 mm and ranking by minimum gripper height identified the heaviest in [80/80 development and test episodes](trials/balance-shortcut-001/balance-shortcut.json), including after rounding heights to millimetres. Joint two velocity alone did just as well. The exposure clock starts at contact, so it samples a different point in the arm's withdrawal depending on the load. This identifies the cube without reading the dial. It leaves the placement problem unsolved.

| Initial Cycles view sent to Astra | After the third probe |
| --- | --- |
| ![Three identical weights in front of the instrument](trials/balance-scale-cycles-astra-001/frames/97e7488cbcd7a72365d5a289925ee1744abd98ff678146c490430b9b838c80e7.png) | ![The heaviest cube on the far right, with the pointer at the opposite end of the scale](trials/balance-scale-cycles-astra-001/frames/d5e71be36165f3384b259cb52e9c0a504650cabc0cddbe2cd0b4f9ef04b142bc.png) |

These are actual decision images from the orthographic camera on level 4, seed 0A. We checked the recorded hashes of the images and their ordering in the model requests. The [Cycles audit](trials/balance-scale-cycles-astra-001/camera.json) measured the red needle and teal marks independently on all 14 exposures across A and B. The worst angle errors were 0.067° and 0.042° respectively. The [original MuJoCo camera run](trials/balance-view-astra-001/camera.json) gave 0.302° and 0.066° on a different set of actions. These checks test readability against MuJoCo, with no external reference photographs.

Independently rendered Cycles resets differed in 25 channel values by one intensity unit each. The new `--share-reset` option reuses a photograph only when all visual inputs match. A Blender test checked one cache miss and one hit, followed by separate renders after contact.

[Astra with the original wrist readings](trials/balance-view-astra-001/) chose cube 2 on both variants and placed it at 109 and 126 mm respectively. [Astra with the Cycles scale camera](trials/balance-scale-cycles-astra-001/) also chose cube 2 and committed at 118 and 122 mm. The analytical placements were 64 and 81 mm. Both experiments scored 0/2. Rendering and telemetry changed together. A [MuJoCo run without wrist readings](trials/balance-shortcut-001/interrupted.json) timed out after the fourth probe on variant A and remains unscored.

The [MuJoCo retry](trials/balance-scale-astra-002/) completed both variants with the same scale-only observation contract. Astra chose cube 2 again and placed it at 107 and 126 mm. Both attempts failed. All [56 image references](trials/balance-scale-astra-002/camera.json) were checked against the saved frames. Across these three completed runs, all six choices of cube were correct and all six placements were too far from the pivot. These are repeated measurements on a single pair.

### Can near-equal loads be separated?

On level 5, A and B exchange the two heaviest cubes. The next seed repeats both orders under opposite ballast. We ran four sets of four, with gaps of 3, 5, 7 and 10 g. Each controller picked the correct cube every time. The remaining errors were in choosing the lever arm. All committed actions were executed by the existing Panda pick-and-place controller with IK.

| Level 5, seeds 0–7 | Episodes | Complete A/B pairs |
| --- | ---: | ---: |
| [Known physical parameters](trials/balance-close-oracle-001/) | 16/16 | 8/8 |
| [25 Hz numeric needle](trials/balance-close-predict-001/) | 14/16 | 6/8 |
| [Six probes with MuJoCo scale RGB](trials/balance-close-dynamic-001/) | 14/16 | 7/8 |

The [Cycles repeat](trials/balance-close-cycles-dynamic-001/) of the first four visual episodes produced the same four commitments and successes. At 3 g separation, changing only the trim moved the estimated placement from 57 to 73 mm. The visual controller failed both variants of seed 5 at 74 mm, settling 6.92° away from level.

The [perspective controller](trials/balance-close-lens-dynamic-001/) also solved those first four episodes. With the same lens on seed 0, [Astra](trials/balance-close-lens-astra-001/) selected the heavier cube in both orders but committed at 92 and 104 mm. The known-parameter controller chose 55 mm both times. Both Astra runs ended on the right stop. The [camera audit](trials/balance-close-lens-astra-001/camera.json) verified 56 image references, one shared reset and a maximum absolute dial error of 0.041° over 14 exposures. This compares the rendered indicator with its simulated pivot.

On [60 separate level 4 test episodes](trials/balance-shortcut-001/balance-scale-vision.json), the four-probe linear estimator solved 30/60 and 7/30 pairs. The six-probe inverse dynamics estimator solved 47/60 and 20/30 pairs. Both the estimator and probe budget changed. Both saw only RGB and the announced reference distance.

The [difficulty review](trials/balance-shortcut-001/balance-matched.json) also constructed two rigs outside the standard split. Six identical probe choices yielded the same six image-derived needle estimates. The full images differed. Both 66 mm placements failed. Repeating the probes and then placing at 68 and 63 mm respectively succeeded. This exposes a limitation of that particular estimator. The [diagnostic](../../tools/check_balance_twins.py) reproduces the physical trials.

```bash
python -m tools.check_balance_shortcut docs/research/trials/balance-shortcut-001/balance-shortcut.json
python -m tools.check_balance_twins
reasoning-bench replay docs/research/trials/balance-close-dynamic-001
```

## Balance after the camera exposure

At level 4, the first decision arrives 320 ms after a cube touches the mat. The most severe impact can happen **after** that image. On seed 0, the Panda placed cube 2 at 250 mm for one probe, then committed at 64 mm in A and 81 mm in B. Both balanced. In A the beam reached the right stop 14 ms after the simulation resumed. The old measurement reported 8.74 N on a single contact. The [full-episode measurement](trials/balance-load-001/production.json) captured a 71.57 N total load and a 14.10 N peak 20 ms mean. The three values in each row are in this order.

An independent [physics check](trials/balance-load-001/summary.json) reproduced all three measurements for eight trajectories. We [reintegrated the first 100 ms of withdrawal](trials/balance-load-001/refine.json) at five time steps from a common paused state. The instantaneous peak in A fell to 67.06 N at 0.125 ms, while the peak 20 ms mean stayed between 14.07 and 14.11 N. The impulse balance includes gravity. This is a local convergence test of a simulated impact. The force peaks have no physical load-cell calibration.

```bash
python -m tools.refine_balance > runs/balance-withdrawal.json
```

## Panda joint speed checks

The [rated joint option](../../tasks/lab/#panda-speed-limits) extends the Flywheel correction to other Panda Lab evaluations. An independent physics review compared the original and extended paths. The [32 archived core Lab runs](trials/bayonet-rated-001/core-steps.csv) had the same trajectories. The measured speed check also catches brief contact-driven motion when finger commands are stationary. A [six-episode replay check](trials/bayonet-rated-001/profile-check.json) includes a Keyhole Track overload and a development Twin Pin success that instead stopped at the speed limit. Each entry gives the outcome, peak speed ratio and elapsed simulation time in seconds.

The [four new Bayonet trials](trials/bayonet-rated-001/) sent the same commands as [the earlier controller](trials/bayonet-load-rim-001/). All four succeeded. On seeds 81 and 85 the rated controller extended the path from 4.39 to 4.41 seconds and reduced the highest speed ratio from 0.9166 to 0.8937. The other two times were unchanged. The [load exchange](trials/bayonet-rated-001/load.json) and [reaction audit](trials/bayonet-rated-001/wrench.json) both used the recorded drive profile.

## Flywheel

The [task guide](../../tasks/lab/#flywheel) describes the two cameras, contact rules and live commands. The Panda must release the wheel before it turns 50° and let it coast to a mark as far as 105° away. A single image shows the goal. The same image can precede very different outcomes from the same wrist motion.

| What Astra saw on seed 12 at reset | Side view after seven motor commands |
| --- | --- |
| ![Ivory pointer and teal target on the stationary scale](trials/flywheel-paired-cycles-astra-001/flywheel-0012/observation-0-0.png) | ![The Panda grips the tab as the pointer turns toward the index](trials/flywheel-paired-cycles-astra-001/flywheel-0012/observation-7-1.png) |

These are the original 512 px Cycles observations. Their hashes appear in the [episode](trials/flywheel-paired-cycles-astra-001/flywheel-0012/episode.json). During visual review the front camera lost the rear index behind the wheel and the wrist blocked the overhead view. Moving the second camera to the right restored visibility. Moving the key light reduced glare on the scale. On the six prototype reset views the calibrated color detector located the mark within 0.21°. Both views matched byte for byte within each recorded pair at reset. Small differences appear in MuJoCo after gripping, even before the probe. The evidence supports reset matching and mark visibility. No reference photograph or real launch measurements were available.

### Can a fixed motion solve both wheels?

For a viscously damped rotor starting and ending at rest, angular impulse equals drag times total rotation. Varying only inertia leaves the required impulse unchanged. The difficulty review found two different ways to exploit the motion of the fingers while opening. The table shows the eventual rest angle in degrees for the same +90° target on both wheels, with ±2.5° tolerance. The heavier rotor comes first on seeds 12 and 24.

| Commands | Seeds | First wheel | Second wheel | Both solved |
| --- | --- | ---: | ---: | --- |
| [Rising flick, fixed drag](trials/flywheel-lift-001/) | 0–1 | 87.88 | 91.31 | Yes |
| [Same flick, paired drag](trials/flywheel-paired-lift-001/) | 12–13 | 104.21 | 76.92 | No |
| [Two-stage wrist motion, paired drag](trials/flywheel-paired-slip-001/) | 12–13 | 92.10 | 90.69 | Yes |
| [Same two stages, speed limits enabled](trials/flywheel-rated-slip-001/) | 24–25 | 29.51 | 45.30 | No |

The second successful motion reached **3.53 times** the speed rating of joint seven. The original controller computed how many 10 ms intervals were needed for the steepest segment, then applied that count to the whole path. The default Flywheel condition scales every segment and enforces measured speed at every physics step. It preserves the exact same bearing order as 12–23. The two earlier groups retain the old drive for reproducibility unless `--rated-joints` is requested.

### Direct motor results

All trials used seven arm joints and jaw aperture. No IK actions or suggested joint targets were supplied. The scripted policies use manually calibrated approach angles and release timings. They infer the target from RGB. The feedback versions use the sum of the two rounded downward pad readings after a short test rotation.

| Condition | Actor | Episodes | Complete pairs |
| --- | --- | ---: | ---: |
| Fixed drag, 0–11 | [Feedback](trials/flywheel-feedback-002/) | 12/12 | 6/6 |
| Paired drag, 12–23 | [Fixed timing after probe](trials/flywheel-paired-fixed-001/) | 6/12 | 0/6 |
| Paired drag, 12–23 | [Feedback](trials/flywheel-paired-001/) | 12/12 | 6/6 |
| Rated, 24–35 | [Gentle feedback](trials/flywheel-rated-001/) | 12/12 | 6/6 |
| Rated, 26–27 | [Gentle feedback, Cycles repeat](trials/flywheel-rated-cycles-001/) | 2/2 | 1/1 |
| Fixed drag, 0–1 | [Astra, named joints, MuJoCo](trials/flywheel-astra-001/) | 0/2 | 0/1 |
| Paired drag, 12–13 | [Astra, named joints, Cycles](trials/flywheel-paired-cycles-astra-001/) | 0/2 | 0/1 |
| Rated, 24–25 | [Astra, named joints, MuJoCo](trials/flywheel-rated-astra-001/) | 0/2 | 0/1 |
| Rated, 26–27 | [Astra, named joints, Cycles](trials/flywheel-rated-cycles-astra-001/) | 0/2 | 0/1 |

Astra grasped and released the tab in all four early trials. For a +90° target the first two launches approached 66.38° and 101.10°. The Cycles trials approached 83.54° and 57.20°. Both the bearing condition and rendering changed between runs. Four trials cannot isolate a camera effect or establish a model success rate. The [first](trials/flywheel-astra-001/bearing.json) and [second](trials/flywheel-paired-cycles-astra-001/bearing.json) sets of saved commands missed again when the time step was halved.

The original feedback probe also exceeded the rated speed by 12.4%. A smaller 7° probe kept the highest measured speed ratio at 0.873. The combined reading was 0.2 N or 0.9 N, separated by a 0.6 N threshold. Other proprioceptive readings also change. The pad readings were sufficient here. Whether an alternative passive motion could work under the speed limits remains open.

On the −90° pair, replacing MuJoCo RGB with Cycles produced identical motor commands, resulting poses and coast telemetry for the Gentle controller. This checks the marker detector under two rendering conditions. The repeated episodes do not add new fixtures to the total.

All four fresh rated Astra runs gripped the tab and respected the speed and drive limits. They reached [104.08° and 58.80°](trials/flywheel-rated-astra-001/bearing.json) for the +90° target and [−95.96° and −82.39°](trials/flywheel-rated-cycles-astra-001/bearing.json) for the −90° target. The nearest miss was 5.96° from the center, outside the 2.5° tolerance. Reintegrating the same commands at half the time step changed each projected angle by less than 0.06°. All four still missed.

### Physics checks

The [bearing audit](trials/flywheel-rated-001/bearing.json) reintegrated all 12 rated trajectories at 0.25 and 0.125 ms. At both steps the feedback sequence succeeded for every bearing. Reconstructing torque from contact forces, moment arms and contact moments matched the hinge constraint torque within 2 × 10⁻¹⁶ N·m. Once released, the constraint torque was zero and rotational energy decreased. The free motion stayed within 0.0047° of the continuous viscous solution. The largest change in projected rest angle between resolutions was **0.81°**. Fingertip release remains a larger source of error than free integration.

The physics review also found a premature stop on an approach to the near tolerance edge. A speed cutoff ended the attempt at 87.479° even though the wheel would reach 87.509°. The evaluator now lets that trajectory enter the band and complete its hold. A [regression test](../../tests/test_flywheel.py) preserves the actual commands.

```bash
reasoning-bench replay docs/research/trials/flywheel-rated-001
python -m tools.audit_flywheel docs/research/trials/flywheel-rated-001 --out runs/wheel-audit.json
```

### Separating spatial interpretation from drag estimation

The [next Flywheel condition](../../tasks/lab/#reading-the-pointer-and-measuring-drag) removes two correlations. The same teal mark can require opposite turns because the ivory pointer starts on opposite sides. Each layout also contains all four combinations of inertia and drag. A layout earns credit only when the controller solves all four.

| Required turn | Front left camera after grasp | Rear right camera at the same instant |
| --- | --- | --- |
| +90° | ![Pointer visible to the left of the hand](trials/flywheel-independent-cycles-001/flywheel-0036/observation-3-0.png) | ![Wrist covers the pointer](trials/flywheel-independent-cycles-001/flywheel-0036/observation-3-1.png) |
| −90° | ![Wrist covers most of the pointer](trials/flywheel-independent-cycles-001/flywheel-0040/observation-3-0.png) | ![Ivory pointer visible below the fingers](trials/flywheel-independent-cycles-001/flywheel-0040/observation-3-1.png) |

These are unmodified images sent to the [Cycles controller](trials/flywheel-independent-cycles-001/) after command three. Switching cameras reveals the line hidden by the wrist. The example controller reads the direction at reset, when visibility is better. Its eight motor sequences and resulting trajectories matched the corresponding MuJoCo camera trials exactly.

| Test at level 3 | Episodes | Complete layouts |
| --- | ---: | ---: |
| [Read only the teal mark and assume the first starting direction](trials/flywheel-independent-index-001/), seeds 36–43 | 4/8 | 1/2 |
| [Read both marks and infer drag from inertia](trials/flywheel-independent-mass-001/), seeds 36–59 | 12/24 | 0/6 |
| [Read both marks and take separate probes](trials/flywheel-independent-001/), seeds 36–59 | 24/24 | 6/6 |
| [Astra with named joints and MuJoCo RGB](trials/flywheel-independent-astra-001/), seeds 36–39 | 0/4 | 0/1 |

The scripted controller reads the two marks from calibrated camera rays. A 7° motion separates the inertias using the vertical pad reactions. A longer turn to −35° accumulates a signed impulse of −1 or −2 mN·m·s, distinguishing the drag coefficients. The sensor sums contact moments and the torques of contact forces around the center of the two pads. The hidden mass properties never enter the readout.

In the recorded separate-probe trials, both MuJoCo images were byte-identical across each set of four through approach and closure. The first wrist motion produced two distinct image pairs per layout. The second probe again produced identical images within each layout. A [frozen-command check](trials/flywheel-independent-001/bearing.json) confirmed all 24 successes at half the time step. The largest change in projected rest was 0.893° or less. This is a calibrated control, and these layouts were used during development.

On the +90° group Astra released at speeds that would bring the wheel to 46.43°, 83.74° and 69.27° in the first three trials. The fourth ended on excessive force before the two fingertips established a grip. All [four outcomes repeated](trials/flywheel-independent-astra-001/bearing.json) at 0.125 ms.

### Sensor offset and changing grip

The same six layouts and 24 bearings were repeated with a simulated yaw sensor offset shared by all four bearings in a layout. The six offsets are +0.95, −0.95, +0.45, −0.45, −0.75 and +0.75 mN·m. The offset accumulates with elapsed time and affects only the reading. No force or torque is applied to the scene.

The [one-way probe](trials/flywheel-offset-single-001/) fell from 24/24 to **14/24**, solving only one complete layout. The [opposing sweeps](trials/flywheel-offset-reverse-001/) solved **24/24 and all six layouts**. Each sweep lasted 750 ms plus 50 ms of settling. Their signed difference cancels the constant component before rounding error. On seed 60 the two readings were −1 and +3 mN·m·s. On seed 61 they were 0 and +2. This separation survived the simulated quantization. It does not establish robustness to time-varying drift.

We also tested a controller that ignores the yaw sensor. It loosens the jaws for a reversal, measures the normal impulse, then closes the fingers before launch. Both [Grip](trials/flywheel-independent-grip-002/) and [Reverse](trials/flywheel-independent-reverse-002/) solved 4/4 on the nominal +90° setup. When sliding friction fell from 1.10 to 1.05, [Grip](trials/flywheel-lower-grip-002/) solved 3/4 and [Reverse](trials/flywheel-lower-reverse-002/) solved 4/4. The missed Grip release approached 66.32°. With friction increased to 1.15, [Grip](trials/flywheel-higher-grip-002/) solved 3/4 and [Reverse](trials/flywheel-higher-reverse-002/) solved 4/4. The failure switched to a different bearing, overshooting to 128.95°. The friction perturbations test the calibration of each probe under the same camera and target conditions.

[Replaying the opposing sweeps](trials/flywheel-offset-reverse-001/bearing.json) at 0.25 and 0.125 ms retained all 24 successes. The largest change in projected rest was 0.811° or less.

[Astra with the two Cycles cameras](trials/flywheel-offset-cycles-astra-001/) solved seed 60 in 11 joint commands. The next reply on seed 61 requested an invalid angle, and on 62 and 63 the wrist drove the disk beyond the 50° limit. We verified all 46 image hashes across 23 calls. Replaying [the successful commands on each bearing](trials/flywheel-offset-cycles-astra-001/exchange.json) gave projected rest angles of 88.15°, 116.44°, 68.29° and 82.63° for the same 90° target. Only seed 60 qualified at either time step. This single success provides no evidence of adaptation across the full layout.

## What changed in Blind Brake

The [task guide](../../tasks/lab/#blind-brake) describes the two-lane collision experiment. An independent [review](blind-brake-review.md) reproduced a bypass by reversing the two impacts. Scoring now checks the collision order, requires the rear receiver to settle, rejects hand contact with either blue puck and scores paired outcomes. Two templates describe the same setup on both variants. The launch timing is up to the actor.

### First attempts

Each row below used seeds 0 and 1, level 3 and a 50 mm target with a 4.5 mm radial tolerance. The actor sent 12 numeric joint commands per trial and could use the public IK templates. Every Astra run took two model calls per episode. Logs retain unsuccessful attempts. The summaries below use the updated pair score over the original action records.

| Policy and observations | Launch durations in seed order | Final front blue x | Episodes | Pairs |
| --- | --- | --- | --- | --- |
| [Astra, MuJoCo and position readings](trials/brake-001/) | 270, 270 ms | 93.9, 56.5 mm | 0/2 | 0/1 |
| [Astra, Cycles and position readings](trials/brake-cycles-001/) | 280, 280 ms | 86.9, 52.9 mm | 1/2 | 0/1 |
| [Astra, Cycles without object readings](trials/vision-001/) | 270, 260 ms | 93.9, 61.7 mm | 0/2 | 0/1 |
| [Private reference](trials/reference-001/) | 350, 290 ms | 49.3, 48.3 mm | 2/2 | 1/1 |

These are individual trials. They cannot establish a renderer effect. In a separate [Friction Lift servo trial](trials/direct-001/) Astra stopped after 13 commands and five calls with no candidate trajectories. That failure could reflect motor control difficulty. The policy still sees the joint limits and a local Jacobian.

### What the policy saw

| [Initial overhead view](trials/vision-001/blind-brake-0000/observation-0-0.png) | [After calibration in a separate review run](trials/review-001/round-001/observation-6-1.png) |
| --- | --- |
| ![Covered calibration and target lanes](trials/vision-001/blind-brake-0000/observation-0-0.png) | ![Oblique camera showing both pucks after the probe](trials/review-001/round-001/observation-6-1.png) |

The first Cycles trial showed subpixel differences from numerical settling. After rounding only the exported poses to six decimals, all three camera PNGs matched exactly across seeds 0 and 1 on the test machine. This preserves the integrated MuJoCo state. The [independent reviewer](trials/review-001/round-001/verdict.json) gave a separate seed 1 run 4/5 for physics and 4/5 for visuals. The [two-step audit](trials/review-001/round-001/audit.json) measured peak hand forces of 2.319 N and 2.154 N. The oblique view partially hides track contact. A simulated score cannot establish the transfer error on a physical robot.

### Harder conditions

The [transfer cases](../../tasks/lab/brake_transfer.py) cross friction with ballast. The table shows launch durations that passed the resting-position sweep at **both** 0.50 and 0.25 ms integration steps. It covers the benchmark's numeric Panda motion, in 10 ms increments over 200–350 ms. Other strokes may work. Both groups use a longer cover with a marked leading edge and a smaller center dot inside the target ring.

| Seed | Target x in mm | Rear amber x after probe in mm | Rear blue x in mm | Launch in ms |
| --- | --- | --- | --- | --- |
| 8 | 47 | −23.0 | 28.6 | 270, 280 |
| 9 | 47 | −13.6 | 47.5 | 320, 330 |
| 10 | 47 | −1.0 | 65.2 | 300, 310 |
| 11 | 47 | −16.4 | 38.3 | 250, 260 |
| 12 | 70 | −6.4 | 56.8 | 240 |
| 13 | 70 | −17.2 | 41.7 | 270 |
| 14 | 70 | −23.0 | 28.6 | 230 |
| 15 | 70 | −16.4 | 38.3 | 210 |

On the original Apple Silicon run, all 16 private references passed across the two steps. The largest endpoint shift was 1.1 mm. Swapping the reference launches within each four-condition group failed 48/48 times across both steps. The original −6 mm decision threshold cannot distinguish any of seeds 12–15. A larger table can still memorize these finite conditions.

Linux CI later found a miss on seed 13, a successful transfer of seed 12's commands to seed 14 on one runner, and a 2.6 mm shift between integration steps on another. We moved the private launch and withdrawal endpoints on seeds 12, 13 and 14 to −80.75, −79.35 and −80.84 mm respectively. The table above describes the original stroke. The public launch still ends at −80.15 mm. The target, scoring tolerance, convergence test and ongoing sensitivity study retain their original settings. See [CI history](https://github.com/asim-group/reasoning_bench/actions/workflows/test.yml) for host-specific results.

After this adjustment, replaying each of the four private launches on all four conditions at both steps on Apple Silicon gave **8/8** successes on the intended condition and **0/24** on other conditions. A near miss remained. Seed 14's 230 ms launch landed at (74.8, −60.9) mm on seed 12 at the coarser step, about 0.4 mm outside the 4.5 mm radius. This small margin warrants caution across hosts.

The [next Linux run](https://github.com/asim-group/reasoning_bench/actions/runs/50667647843) passed on Python 3.12. On the 3.11 runner, seed 14 still moved from 69.2 to 71.4 mm with the finer step, exceeding the 2 mm convergence limit. New 70 mm runs use eight substeps, giving **0.25 ms** per integration step and **0.125 ms** for the audit. On Apple Silicon the corresponding seed 14 endpoints were 70.98 and 71.53 mm. An extra check at 0.0625 ms yielded 71.90 mm. Archived episodes and the sensitivity worker retain their original steps. The landing radius and convergence limit are unchanged.

### Can one sequence explain the successes?

On the [70 mm transfer group](trials/transfer-001/) Astra received byte-identical initial Cycles images, the language goal, joint feedback and candidate IK poses. Numeric object telemetry was withheld. It made two calls per episode. In seed order 12–15, it chose 230, 250, 230 and 210 ms. The last two launches succeeded for a **pair score of 1/2**.

| How the commands were selected | 0.50 ms integration | 0.25 ms integration |
| --- | --- | --- |
| Recorded commands on their original condition | 2/4 | 2/4 |
| Best single recorded sequence held fixed | 1/4 | 1/4 |
| Swap the commands within each adjacent pair | 0/4 | 0/4 |

This [32-replay comparison](trials/transfer-001/cross-replay.json) establishes that the successful trajectories were sensitive to the hidden condition. Sampling variation can still change model responses. Establishing causal use of the probe requires repeated trials with swapped or withheld **observations** before the agent decides. The swaps above exchange completed commands.

```bash
python tools/check_brake_transfer.py docs/research/trials/transfer-001 --out runs/transfer-replay.json
```

The [initial critic](trials/transfer-001/blind-brake-0012/initial-verdict.json) flagged a blocked view of the impacts. The [updated inspection sheet](trials/transfer-001/blind-brake-0012/contacts.png) follows the same failed commands with separate views of the rear and front collisions. Each peak comes from summed normal forces at a physics substep and uses the corresponding pre-integration pose. The critic's rating concerns the presentation and simulation. The [failed rollout](trials/transfer-001/blind-brake-0012/audit.json) stays in the evaluation.

### Does the agent use the probe images?

In the [first camera experiment](trials/image-swap-001/) the Panda executed the same six public calibration commands on seeds 8 and 9. Both use a 50 g front receiver and a 47 mm target. Sliding friction is 0.18 or 0.12. We held the language, action schema, joint feedback, action history and public waypoints byte-identical. The actor never received object coordinates. Only the two camera images varied.

| [Higher friction](trials/image-swap-001/8-top.png) | [Lower friction](trials/image-swap-001/9-top.png) | [Stale camera](trials/image-swap-001/frozen-top.png) |
| --- | --- | --- |
| ![Shorter slide after calibration](trials/image-swap-001/8-top.png) | ![Longer slide after calibration](trials/image-swap-001/9-top.png) | ![Initial gripper and puck positions](trials/image-swap-001/frozen-top.png) |

We sampled **nine independent Astra decisions** in three blocks, once per image set in each block. Each decision was replayed on both physical variants at 0.50 and 0.25 ms, for 36 simulations. A matched replay uses the world that produced the camera images. A swapped replay uses the other world. Both share the exact same model decision. A stale input repeats both initial frames, including the open gripper, despite the post-probe proprioception. The two fixed controls reuse one post-probe decision across both worlds within each block.

| Input assignment | Wins at both resolutions | Both variants solved | Mean radial error at 0.25 ms |
| --- | --- | --- | --- |
| Matched | 0/6 | 0/3 | 28.7 mm |
| Swapped | 1/6 | 0/3 | 35.0 mm |
| Stale full frames | 1/6 | 0/3 | 12.8 mm |
| Fixed higher-friction images | 0/6 | 0/3 | 44.1 mm |
| Fixed lower-friction images | 1/6 | 0/3 | 19.6 mm |

Astra chose 250, 230 and 220 ms on the higher-friction images and 260, 280 and 260 ms on the lower-friction images. The direction of the adjustment was consistent across the three blocks, but all six matched launches missed. These data do not establish reliable visual calibration. This trial varied friction only. The first randomized order put seed 8 last in every block, so position effects remain possible. New runs counterbalance each condition across the three positions. Every three-block group uses each position exactly once per condition.

```bash
python tools/check_probe_feedback.py --verify --out docs/research/trials/image-swap-001
python tools/check_probe_feedback.py --pair 14 --repeats 3 --out runs/ballast-probe
```

Verification checks saved camera digests, reconstructs the common request and reruns the recorded joint vectors offline. The second command makes new model calls and requires Blender. A public IK library supplies the stroke paths in this diagnostic. The agent must send the six numeric launch vectors in a single response.

## Can Astra weigh a case with direct joint control?

On Friction Lift level 3, seed 11, Astra received MuJoCo RGB, object positions, joint feedback, a local Jacobian and simulated forces from the two rubber finger pads. It had eight calls, with no supplied IK vectors or executable skills. The [first run](trials/direct-pads-001/) stopped after three commands when a later vector omitted the gripper opening. We kept that failure and required nine entries per vector in the response schema.

In the [second run](trials/direct-pads-002/), the fourth command lifted the middle case. The simulated pads carried 1.850 and 1.368 N over the last 100 ms. Their sum of **3.218 N** matches the model weight of that heavy case. The light case on the right weighs 0.922 N. Astra moved the middle case to within **2.2 mm** of the mark in 14 commands and stopped without testing another case. Both trials scored zero. The [side view](trials/direct-pads-002/friction-lift-0011/observation-9-1.png) shows the placement attempt.

This separates a successful transport from a failed choice on one layout. The policy had no prior mass scale. Comparing two lifts could supply a relative reference. The force readings are simulated contact reactions. Hardware noise, drift and pad compliance still need measurement.

## Ballast Bridge

The [new paired experiment](../../tasks/lab/#ballast-bridge) tests whether the robot can use a test lift to distribute a load. On the first design a simple controller could always put the pier on the side indicated by pitch torque. We moved the pedestal off center and put a second insert inside some beams. Now the same torque can require **opposite placements**.

On level 3 seeds 8 and 9 the pedestal stands at X = −22 mm. The target deck center is at X = 0. Both beams carry a 75 g insert at −73 mm. Adding 255 g at the center preserves the first moment about the grip. It moves the center of mass from −33.2 mm to −13.0 mm, across the pedestal. The first beam needs the pier at −85 mm. The second needs it at +41 mm.

### Results with Astra

All rows used Cycles images and 30 available motor commands. The first two runs used the original fine-grained sensor outputs and hid object coordinates. The last two used the rounded readings described below and supplied object coordinates. Only compare interfaces within those last two rows. The last column replays each action sequence on the other member of the pair. A replay counts only if it succeeds at both 2 and 1 ms.

| Trials | Interface | Seeds | Calls allowed per episode | Episodes solved | Pairs solved | Swapped |
| --- | --- | --- | --- | --- | --- | --- |
| [Central pedestal](trials/bridge-astra-001/) | IK options | 0–1 | 5 | 2/2 | 1/1 | 0/2 |
| [Offset pedestal](trials/bridge-astra-002/) | IK options | 8–11 | 5 | 4/4 | 2/2 | 0/4 |
| [Rounded sensors](trials/bridge-joints-003/) | IK options | 8–9 | 8 | 2/2 | 1/1 | 0/2 |
| [Rounded sensors](trials/bridge-direct-001/) | Direct joints | 8–9 | 8 | 1/2 | 0/1 | 0/2 |

With direct joint control, Astra generated the seven joint positions, jaw aperture and duration for each motion. It had a local Jacobian and no proposed arm poses. Both first lifts gave a signed pitch moment of −0.054 N·m at the policy's resolution. It placed the pier on the correct side both times. On seed 9 it finished in 24 commands. On seed 8 it ran out of calls after command 20 while still holding the beam 40.5 mm above the goal.

For a [separate continuation](trials/bridge-more-001/ballast-bridge-0008/episode.json) we replayed the same 20 commands and checked the full trajectory, fingertip history and physics before resuming. Astra completed seed 8 using **11 calls and 25 commands in total**. The original eight-call result remains a failure. The pedestal and movable pier carried 1.370 and 0.249 N after withdrawal. The same 25 commands succeeded again at 1 ms. Replaying them on seed 9 at 1 ms let one end fall onto the worktop.

| Seed 8 · 165 g · 11 calls including continuation | Seed 9 · 420 g · 8 calls |
| --- | --- |
| ![Pier on the left after release](trials/bridge-more-001/ballast-bridge-0008/after-release.png) | ![Pier on the right after release](trials/bridge-direct-001/ballast-bridge-0009/after-release.png) |

These are post-run renders of the measured final poses. The [task guide](../../tasks/lab/#ballast-bridge) shows two actual policy frames. The camera reviewer checked that the sealed insert stays invisible and that both renders match on the initial pair. The new Cycles materials use brushed alloy, a cut edge, recessed fasteners and a stippled grip. The light, wood and finish are synthetic. We have no measured real camera or material reference.

### What the critics caught

- **A partial lift could pass.** An independent physics reviewer tilted the beam by 6.8° until its center reached 20.2 mm. A corner was still loaded by the table. The revised check requires 100 continuous milliseconds with both fingertips carrying the beam and no other contact above 0.05 N. The [regression test](../../tests/test_ballast_bridge.py) replays the tilted motion and a second attempt that moves the pier first.
- **Pressure before lift could identify the insert.** On seeds 8–15 at two time steps, a fitted rule using only the initial squeezing pressure chose correctly in 16/16 simulations. After limiting sensor precision it scored 8/16 and solved zero complete pairs. At the same precision the controller using the ratio of moment to weight solved 16/16. The [public example](../../examples/ballast_bridge.py) implements that estimate. These are checks on known cases, with supplied IK options.
- **Camera pixels could leak load.** Settling produced micrometre differences. Both cameras now render a scratch pose with rounded beam, arm and finger coordinates. The controller and scoring still integrate the original state. We verified identical post-squeeze images for seeds 8 and 9, and identical public requests for seeds 8–11. This check covers the prescribed motion. Different probing actions may produce legitimate differences.

The chosen sensors and public motion library still make this task solvable. Swapping complete trajectories establishes sensitivity to the hidden condition. It cannot tell us whether Astra used torque, proprioception or other cues. We need tests with a continuously variable support position, unfamiliar contact materials and a target load split to assess transfer.

Reproduce the stored outcomes offline with the following commands. The cross-replay tool records the mechanical outcome after the last stored command. A log ending at the agent's call limit therefore appears as `plan_ended` during that replay.

```bash
reasoning-bench replay docs/research/trials/bridge-direct-001
reasoning-bench replay docs/research/trials/bridge-more-001/ballast-bridge-0008
python tools/check_bridge_transfer.py docs/research/trials/bridge-direct-001 --out runs/bridge-cross.json
```

The following command makes new Astra calls. It keeps the original motor budget and requires a separate directory.

```bash
python tools/extend_bridge_trial.py docs/research/trials/bridge-direct-001/ballast-bridge-0008 \
  --total-calls 14 --out runs/bridge-continuation
```

## Load Share

The [new paired task](../../tasks/lab/#load-share) asks for a specific fraction of the beam's weight on a movable pier. It replaces the choice between two marked sites with a continuous decision. The evaluator measures the upward component of the MuJoCo contact forces from the pier on the beam after withdrawal. The denominator is the beam's weight. This avoids counting the pier's own mass or normalizing away missing support.

### Attempts to bypass the task

The difficulty reviewer solved the first design with a two-bin rule. Pick the side from the sign of the hand moment, then put the pier 60 mm away if the measured weight exceeds 2.75 N and 86 mm away otherwise. That rule ignored the requested fraction. It passed all 32 initial trials on 16 seeds at two time steps. The first four level 3 seeds remain calibration cases. Starting at seed 4, two beams can have the same weight yet require different spans. The same beam also reappears with a different target fraction. A second group reverses the internal offsets. Subsequent groups vary the spans and fractions.

In the [new controls](trials/share-controls-004.json), each policy made its own test lift and used the same public motion templates. The table shows results at 2 ms. Repeating at 1 ms gave the same passing seeds.

| Placement rule on seeds 4–11 | Episodes | Complete pairs |
| --- | --- | --- |
| 73 mm on the side inferred from touch | 2/8 | 0/4 |
| 2.75 N threshold and side from touch | 1/8 | 0/4 |
| Pitch moment divided by weight and requested fraction | 8/8 | 4/4 |

The [third rule](../../examples/load_share.py) uses a static lever model. It also passed 64/64 rollouts across seeds 4–35 at 2 and 1 ms. The largest absolute load error was 0.399 percentage points. Solving this distribution with a short controller remains possible. These results establish sensitivity to the hidden load and goal in the sampled trials. They do not establish that an agent uses a learned world model.

### Contact and sensor review

The physics reviewer found an early tolerance let a fixed pier pass by shifting the deck. The revised tests constrain both bodies' orientation and tighten centering. The [fixture sweep](trials/share-fixtures-004.json) sampled 10,368 placements over seeds 4–11 at two integration steps, with spans from 55 to 90 mm in 1 mm increments, three deck offsets and six yaw combinations. Each setup settled freely for 350 ms. No tested passing span was shared across a ballast swap or a goal swap. The closest sampled spans were 10 mm apart for a ballast change and 3 mm apart for a goal change. These are measurements on a finite grid. The sweep omits robot motion and cannot earn task credit.

The original rounded readings were too coarse for some narrow bearings. Level 3 transfer trials use 0.02 N and 0.0002 N·m increments for the simulated downward force and pitch moment. The standard two-pad squeeze still has identical actor requests on seeds 4, 5, 6, 7 and 12. The subsequent lift yields distinct measurements. The sensor model lacks measured noise and drift. Submillimeter placement accuracy on a real arm is an open question.

### Astra trials

All rows used Cycles RGB, simulated pad readings and a 30-command allowance. The first two runs included numeric object coordinates. Each row is a single run per seed.

| Control and seeds | Episodes | Both twins | Calls used per episode |
| --- | --- | --- | --- |
| [Direct servo, calibration 0 and 1](trials/share-servo-001/) | 2/2 | 1/1 | 13, 11 of 14 |
| [Joint templates, transfer 4, 5, 8 and 9](trials/share-joints-001/) | 4/4 | 2/2 | 4, 5, 4, 5 of 8 |
| [Direct servo with coordinates, transfer 4 and 5](trials/share-servo-transfer-001/) | 1/2 | 0/1 | 4, 13 of 14 |
| [Direct servo without coordinates, transfer 4 and 5](trials/share-servo-vision-001/) | 0/2 | 0/1 | 14, 14 of 14 |

The [calibration commands](trials/share-servo-001/cross-replay.json) and [template-assisted commands](trials/share-joints-001/cross-replay.json) all reproduced at both time steps. None succeeded after changing only the hidden ballast. All four template-assisted trajectories also failed when [only the requested load changed](trials/share-joints-001/goal-replay.json). All swapped runs passed the physics validity checks. The measured loads on transfer seeds 4, 5, 8 and 9 were 29.765%, 30.057%, 34.825% and 34.879%. The first two targets were 30% and the last two were 35%.

With direct control and numeric positions, the simulated hand overloaded at 150.084 N on the tenth command of seed 4. Seed 5 succeeded in 26 commands. With live object coordinates withheld, both trials reached the call limit. Their load fractions were within tolerance at 30.46% and 30.04%. The deck missed Y by 6.0 and 2.2 mm respectively. The 0.7 mm tolerance spans just 0.66 pixels in the overhead view on seed 4. These trials cannot isolate the effect of removing telemetry.

On seed 4 the gripper reached Y = 90.16 mm while the pier sat at 80.7 mm. The target was 90 mm. The off-center grasp explains how accurate hand motion could leave the pier 9.3 mm short. The visual reviewer measured an 8.6 pixel shift in the overhead image. The foot overlaps the ruler and the deck hides the bearing. A [separate continuation](trials/share-vision-more-001/load-share-0004/) reproduced all 24 actions and gave Astra the [post-release view](trials/share-vision-more-001/load-share-0004/observation-24-0.png). It stopped on call 15 with six motor commands left. The original score stands.

The visual reviewer adjusted the worktop material and lighting used for policy inference. In the 512 px overhead image, the mean brightness difference across the pedestal shadow rose from 31 to 49 on an 8-bit grayscale. Median local contrast of the 41 printed ticks rose from 24.7 to 26.0. The lift still obscures tick marks from some views. The reset PNGs matched across the first pair and the squeeze images matched for seeds 4 and 5 in both renderers. No matched physical camera or instrumented rig was available for this comparison.

| Earlier lighting | Actual Astra input |
| --- | --- |
| ![Earlier bench and ruler](trials/share-servo-001/before-reset-top.png) | ![Updated bench and ruler](trials/share-servo-001/load-share-0000/observation-0-0.png) |

Reproduce the fixture checks and the goal swap from the repository root.

```bash
python tools/measure_load_share.py --workers 2 --out runs/share-fixtures.json
reasoning-bench replay docs/research/trials/share-joints-001
python tools/check_bridge_transfer.py docs/research/trials/share-joints-001 \
  --swap-goal --out runs/share-goal-swap.json
```

## Offset Socket

The [task guide](../../tasks/lab/#offset-socket) describes a carrier with a concealed, eccentric pin. We wanted to separate errors in positioning the hand from errors in locating the part within the grasp. The carrier is a free rigid body. An opaque cradle hides its underside at reset. A second fixture has a narrow receiving opening and four solid supporting surfaces. A misplaced pin strikes the rim under simulation. Success requires geometric containment, seating depth, correct orientation, support through the plate, withdrawal and a stable hold.

The simulated carrier represents a balanced 180 g assembly. Its center of mass sits 4 mm above the plate center. Its principal moments are 185, 134 and 253 × 10⁻⁶ kg·m². These bulk properties stay fixed across offsets, modeling internal counterweights. A mechanics reviewer reconstructed the moments using a lightweight core and eight adjustable internal masses. The model uses the resulting rigid-body properties directly. Real tolerances, flexure and friction remain unmeasured.

### What the agent saw

| Right view along −X | Front view along +Y |
| --- | --- |
| ![Pin visible beneath the lifted plate from the right](trials/socket-joints-001/offset-socket-0000/observation-5-1.png) | ![Same pin seen from the front](trials/socket-joints-001/offset-socket-0000/observation-5-2.png) |

The two images come from the same Astra request after the fifth command. The new Cycles materials use directional surface texture on the carrier, pin and machined fixture. The right view of seed 0 shows why geometry matters. Reading the pin against the closer face scale gives about −30.25 mm instead of −33 mm, an error larger than the 2.5 mm clearance. The prompt supplies the camera positions and field of view. The complete nonvisual agent requests matched through pickup and lift for seeds 0–3.

### Physical replay

All four Astra runs below withheld numeric object measurements. The robot retained proprioception and simulated fingertip sensors. The motor budget was 20 commands. Each run samples one pair, so the results do not estimate general performance.

| Cycles run | Commands per trial | Model calls | Solved |
| --- | --- | --- | --- |
| [Joint templates, 0 and 1](trials/socket-joints-001/) | 12, 11 | 5, 4 | 2/2 |
| [Direct servo, 0 and 1](trials/socket-servo-001/) | 17, 13 | 9, 9 | 2/2 |
| [Joint templates, screened 24 and 25](trials/socket-slot-001/) | 13, 13 | 6, 6 | 2/2 |
| [Direct servo, screened 24 and 25](trials/socket-slot-servo-001/) | 17, 17 | 14, 11 | 0/2 |

All six successful trajectories seated the plate at both 1 and 0.5 ms integration steps. The first loaded contact with the receiver was the plate in every case. The pin carried no measured contact force. Replaying the same commands with the adjacent trial's hidden offset caused the pin to hit first and the hand to overload on all 12 swaps. Compare the [direct-control traces](trials/socket-servo-001/cross-replay.json) and [screened traces](trials/socket-slot-001/cross-replay.json). This measures sensitivity to the hidden geometry. It cannot establish how the agent inferred the offset.

On the screened pair without IK suggestions, the pin hit first in both trials. Seed 24 missed by 5.08 mm on X at first contact and exhausted the model call budget. Seed 25 missed by 3.58 mm on X and overloaded the hand. Both failures persisted on [replay at half the timestep](trials/socket-slot-servo-001/cross-replay.json). Separately, the privileged reference seated all 32 plates on seeds 24–55 at both integration steps. Swapping the hidden offset with the paired trial caused all 64 reference replays to overload.

### Testing shortcuts and camera dependence

A difficulty reviewer fit a rule to the difference between fingertip loads during a light test press. It solved the four original level 3 layouts at both step sizes but missed all eight additional layouts tested on seeds 8–11 and 16–19 at the nominal step. A policy can still explore by touch. The [public RGB controller](../../examples/offset_socket.py) solved all [six open trials](trials/socket-vision-001/), [two screened trials](trials/socket-vision-002/) and [four trials varying one coordinate](trials/socket-vision-003/). It uses the two rays and public joint templates.

For the [view intervention](trials/socket-vision-003/view-swap.json), we kept the controller and physical trial fixed, replacing one recorded image with its twin's image before computing the descent. The matched reconstruction reproduced every recorded command. Results agreed at both integration steps.

| Changed pin coordinate | Matched | Replace earlier right | Replace later front | Replace both |
| --- | --- | --- | --- | --- |
| Y only, 32 and 33 | 2/2 | 0/2 | 2/2 | 0/2 |
| X only, 40 and 41 | 2/2 | 2/2 | 0/2 | 0/2 |

This tests the scripted estimator. The model harness repeats the previous decision's two horizontal images alongside the current three on screened trials. The agent can use both views in one request. Persistent memory remains untested. Perspective also conveys some information about depth in each image.

The reviewer found that lifting to 166.1 mm could expose thin strips of the pin through both original 20 mm slots. Seeds 24–47 retain that geometry for replay. From seed 48 the slots are 14 mm high. A geometric test bounds the ray envelope during a centered vertical lift. Tilted or off-axis inspection could change visibility. The [RGB controller seated both revised cases](trials/socket-vision-004/).

```bash
python tools/check_socket_transfer.py docs/research/trials/socket-servo-001 --out runs/servo-trace.json
python -m tools.check_socket_views docs/research/trials/socket-vision-003 --out runs/view-intervention.json
```

## Inertial Trim

The [task guide](../../tasks/lab/#inertial-trim) explains the control modes. In this experiment a vertical test lift leaves the hidden mass centered. The Panda has to change the state it is trying to infer. In the default pair, placing the case at the exact center requires a load split of 38% left and 62% right. That requires an internal displacement of about 28.8 mm to the right.

### Physics and cameras

The free carrier and handle together weigh 130 g. Another 130 g travels on an unactuated prismatic joint with ±55 mm stops. The simulated guide combines dry friction of 0.10 or 0.22 N and viscous damping of 0.35 or 0.70 N·s/m. The housing encloses the travel range. MuJoCo joint limits represent the stops. The evaluator monitors relative speed and stop compression at each integration step. The 0.8 m/s and 1.3 mm limits bound the tested simulation regime. Hardware limits remain unknown.

Scoring uses measured contact reactions, with both supports together carrying the 2.5506 N weight within 1%. After withdrawal, the placement and force tests must hold continuously for 250 ms. As a cross-check, the right fraction for level point supports is approximately `0.5 + (carrier_x_mm + slider_x_mm / 2) / 120`. Every successful control run below agreed within 0.1 percentage point using the rounded case position. The slider trace and bearing readings are available to the evaluator after the episode.

A physics reviewer found that slowly pitching the wrist by 5.197° could solve seed 1 using gravity alone. The first 24 [calibration cases](trials/trim-checks/validation.jsonl) preserve that possibility. **Seeds 24 and above** enforce 1.5° maximum tilt at every substep. The same maneuver on seed 26 stopped at command six. The reference stayed below 0.228° in all 48 level-transport checks.

The visual review caught clipping near the ends of the stroke and ruler marks narrower than one pixel. The overhead camera now spans 34°. A separate close-up faces the supports on level-transport trials. The reviewer counted all 29 ticks at 10.79 pixels per 5 mm on the [approach](trials/trim-checks/approach.png) and [seated](trials/trim-checks/seated.png) images. Top and side views cover pickup, which is partly outside this close-up. The 34° view covers neutral strokes to ±100 mm. Longer sweeps can leave this frame. The paired RGB test compares the actual camera outputs after lifting, before lateral motion. The images use simulated materials and lighting. There is no matched physical footage yet.

### Wide joint sweeps

On seed 24, direct servo control took the tool to X = −322 mm. Projecting the carrier corners throughout that trajectory showed partial clipping in the top view for 3.835 simulated seconds. The side view retained the case. Seeds 48–71 duplicate the 24–47 physics with a 62° overhead lens so the same motion can be compared under two views. The wider camera trades pixel density near the grip for coverage. Report camera conditions separately.

| Seed 24, 34° policy input | Seed 48, 62° fixed-command replay |
| --- | --- |
| ![Only one end of the carrier remains in the left of the frame](trials/trim-checks/sweep-34.png) | ![The wide camera includes the carrier at the same instant](trials/trim-checks/sweep-62.png) |

The images show command 11. The replay matched the original joint trajectory, fingertip observations, slider trace and final bearing forces. A new model run would be needed to measure any effect on decisions.

### Does this controller use the measured moment?

The [public controller](../../examples/inertial_trim.py) moves 60 mm in 240 ms and returns in another 240 ms. It uses the settled pitch moment from the outbound motion to choose the duration of a longer acceleration and braking stroke. For example, seeds 24 and 25 gave −0.0164 and −0.0074 N·m. The controller chose 620 and 510 ms, yielding 61.905% and 61.972% on the right at 0.5 ms. The times and response thresholds are calibrated on the simulator.

| Level 3 controller | Seeds | 0.50 ms | 0.25 ms |
| --- | --- | --- | --- |
| Privileged reference | 24–47 | 24/24 | 24/24 |
| [Fixed motions](../../examples/trim_fixed.py) selected by requested side | 24–31 | 4/8 | 4/8 |
| Public controller with measured moment | 24–47 | 24/24 | 24/24 |
| Same controller with one reading from its twin | 24–47 | 0/24 | 0/24 |

The [fixed motions](trials/trim-checks/level.jsonl) were calibrated for 38% and 62%. They solved one episode in each of four pairs. The [single-reading intervention](trials/trim-checks/swapped.jsonl) verified the original measurement before replacing it and kept the physical trial unchanged. The smallest resulting load error was 6.682 percentage points. This isolates dependence on one measurement in the scripted controller. A four-bin rule works here, so these results leave open whether the task requires a richer predictive model.

The [friction stress check](trials/trim-checks/stress.jsonl) changed one parameter on an offline copy. A 2% reduction in dry friction made the seed 12 reference miss at both resolutions. With a 2% increase on seed 6, the measured load changed from 60.446% to 60.518% as the integration step halved, crossing the 60.5% cutoff. The outcome is sensitive to numerical resolution near that boundary. Physical calibration and transfer remain open.

### Astra trials

Both runs used level 3, seeds 0 and 1, ray-traced top and side RGB, joint feedback and simulated fingertip readings. Numeric object poses were withheld. The target was 38% right. Each trial allowed 20 commands. Call budgets differed, so these individual trials cannot establish which interface is stronger.

| Astra interface | Commands | Model calls | Episodes | Pairs |
| --- | --- | --- | --- | --- |
| [Neutral joint templates](trials/trim-joints-001/) | 10, 18 | 5, 9 | 1/2 | 0/1 |
| [Direct servo with local Jacobian](trials/trim-servo-001/) | 20, 16 | 11, 14 | 1/2 | 0/1 |

With templates, seed 0 exceeded the simulated rail speed bound at 0.80171 m/s. Seed 1 reached 38.766% after two final correction strokes. In direct servo, seed 0 reached 37.379%. On seed 1 the slider was already at −28.22 mm when the call budget ran out with the case still in the gripper.

Both successful sequences reproduced at 0.25 ms. Moving the same commands to the paired carrier gave 51.644% with [templates](trials/trim-joints-001/cross-replay.json) and 49.597% with [direct servo](trials/trim-servo-001/cross-replay.json) at 0.50 ms. These are fixed-command replays. The model had no opportunity to correct its actions during the swaps.

### A nominal success failed on refinement

The [level-transport run](trials/trim-level-servo-001/) gave Astra the three RGB views and local Jacobian without IK suggestions. The 14-call budget was the same for both episodes. On seed 24, 17 commands placed the case at 62.538% right load with a maximum tilt of 1.138°. Seed 25 used 15 commands and reached the call limit while still holding the case. The recorded result was **1/2 episodes, 0/1 pairs**.

On seed 24, the [same commands at four integration steps](trials/trim-checks/refined-024.json) produced different outcomes. At 0.5 ms the slider ended at +29.43 mm. At 0.25, 0.125 and 0.0625 ms it ended at +16.86, +16.57 and +16.82 mm. All three finer replays missed the 62% target, carrying 57.304%, 57.186% and 57.284% on the right. After command 11 alone, slider position differed by 12.56 mm between the two coarsest runs.

**New Inertial Trim runs integrate at 0.25 ms by default.** The motor trajectory clock remains at 100 Hz. Legacy runs replay at their recorded resolution, preserving the original score and the counterexample. Agreement among the three finer replays concerns one fixed trajectory. A live policy at a finer step could choose different corrections.

On [retesting at 0.25 and 0.125 ms](trials/trim-checks/finer-level.jsonl), the reference and the public diagnostic controller each solved seeds 24–47 at both resolutions. The fixed control still solved 4/8 at each step. Omit `--legacy` below to use these finer settings.

```bash
python -m tools.refine_trim docs/research/trials/trim-level-servo-001/inertial-trim-0024/episode.json --out runs/trim-refinement.json
python -m tools.check_trim --legacy --level-transport --out runs/trim-level.jsonl
python -m tools.check_trim --legacy --level-transport --swap-from runs/trim-level.jsonl --out runs/trim-swap.jsonl
python -m tools.check_trim --legacy --friction-stress --out runs/trim-stress.jsonl
python tools/check_socket_transfer.py docs/research/trials/trim-servo-001 --out runs/trim-replay.json
```

## Keyhole Track

The [task guide and policy images](../../tasks/lab/#keyhole-track) show how the 32 mm square brass foot moves below a slotted plate. The gripper cannot put the foot straight down at the finish. At level 3, the foot must pass one obstacle with its center above 51 mm and the other below 25 mm, assuming it stays upright. Both regimes must be reached without the stem leaving the slot.

The evaluator checks the actual stem axis at the roof midplane on every physics step. Moving the key back out resets the passage history. To pass, the last insertion must include crossings of both gate planes in order. The baseplate must then support the full 226 g key within 1% while the gripper withdraws. The key is a free MuJoCo body with frictional contact. No attachment holds it to the hand.

### Harder variants and a contact shortcut

Seeds 0–7 place the gates at X = ±27 mm. A [fixed-height control](trials/key-checks/flat-easy.jsonl) crossed both at a nominal foot height of 38 mm on all four tested level 1 cases. It [missed all four](trials/key-checks/flat-hard.jsonl) on level 3. Both outcomes repeated at 1 and 0.5 ms. Contact sensing can also identify the first obstacle on these fixed layouts, so vision is one possible strategy.

Seeds 8–15 move the two gates together. An independent reviewer changed height at X = −7 mm for every case in a [four-seed pilot](trials/key-checks/jam.json). The same commands passed both members of each pair. The key tilted and slid against the gates, accumulating 5.53–5.63 N·s on the misplaced attempts. Peak forces below 18 N made this easy to miss.

From seed 8, the evaluator limits the total normal impulse between the key and both gates to 0.5 N·s and the summed instantaneous normal force to 75 N. A violation stops the run on the first integration step that exceeds a limit. These are experimental contact budgets. They have no measured correspondence to a hardware damage threshold. The revised check retained the four contact-free pilot passes across two resolutions and stopped the other four. A [controller using the correct gate order but always changing height at X = 0](trials/key-checks/center.jsonl) failed all eight trials at both resolutions.

From seed 16, the centers are 46 mm apart. Subtracting the 32 mm foot width and 8 mm gate thickness leaves a 6 mm window for an upright height change. The two candidate windows can now lie on the same side of the center line. In the default pair, the midpoint moves from +5 to +17 mm while the order stays fixed.

### Testing by touch

The [TouchProbe controller](../../examples/keyhole_track.py) starts low and approaches the first obstacle at a fixed X distance of 46.5 mm from center. A difference above 0.1 N between the two pad compression readings triggers a retreat and a higher second approach. The policy reads the task description, joint templates and pad forces. It ignores object telemetry.

On the [fixed-position cases](trials/key-checks/probe.jsonl), it solved 8/8 at both integration steps without RGB. Peak gate contact stayed below 6 N. The same probe solved 0/4 on seeds 20–23 at both steps. Two of those trials reached the contact budget before the probe finished. A more adaptive tactile controller could still succeed.

```bash
reasoning-bench run --task keyhole-track --interface joints --level 3 --seeds 0 1 \
  --policy examples/keyhole_track.py:TouchProbe --out runs/key-touch
```

### What one front image changes

The [public RGB controller](../../examples/keyhole_track.py) locates the outside edge of a visible gate, estimates its position from camera calibration and interpolates the public joint grid. The [full CLI run](trials/key-public-001/) solved both default episodes. For the controlled comparison below, only the first front image enters the script. The prompt, numeric request and physical setup stay fixed. The intervention replaces that frame with its twin's before planning.

| Level 3 camera | Seeds | Matched at 1 ms | Swapped at 1 ms | Matched at 0.5 ms | Swapped at 0.5 ms |
| --- | --- | --- | --- | --- | --- |
| [MuJoCo](trials/key-checks/mujoco.jsonl) | 8–23 | 16/16 | 0/16 | 16/16 | 0/16 |
| [Cycles](trials/key-checks/cycles.jsonl) | 20–23 | 4/4 | 0/4 | 4/4 | 0/4 |

Every matched path cleared both gates without contact. All swaps hit the contact budget. The maximum absolute midpoint error was 0.28 mm on the MuJoCo set and 0.15 mm on the smaller Cycles set. The hashes verify that swapping the frame produced the twin's command sequence. This test establishes which measurement drives the scripted policy. The overhead camera also reveals some gate geometry, and the tactile channel remains available to other policies.

### Astra trials

With ray-traced RGB, joint feedback and no numeric object measurements, [Astra using the calibration grid](trials/key-joints-001/) solved both fixed layouts on seeds 0 and 1. It used 18 and 16 motor commands in 9 and 7 calls. The foot crossed the first gate at 59.916 and 18.709 mm respectively. Neither run registered gate contact. The [matched commands passed at both resolutions](trials/key-joints-001/cross-replay.json). Swapping the physical gate order caused all four replays to fail. A replay tests the trajectory's sensitivity to geometry. It cannot identify which evidence drove the model's decision.

[Direct servo](trials/key-servo-001/) also solved both fixed layouts without any IK candidates. The two trajectories used 18 and 23 commands in 13 and 15 calls. Both passed again at the finer step and [neither transferred to the opposite gate order](trials/key-servo-001/cross-replay.json).

On the [narrower windows with the calibration grid](trials/key-precision-joints-001/), Astra solved seeds 20 and 21 in 19 and 18 commands, using 8 calls each. The tool started the height change at X = 4.55 and 16.82 mm, close to the physical midpoints at +5 and +17 mm. [Both trajectories passed at both integration steps](trials/key-precision-joints-001/cross-replay.json) with zero gate force. Every swapped replay hit the gate contact budget. This pair remains solvable with the grid and the initial images despite the narrower window.

[Removing all images](trials/key-no-rgb-001/) still gave Astra two successes on seeds 0 and 1, each in 19 commands and 8 calls. This run supplied the calibration grid, measured handle position, joint state and finger loads. The initial observations and first five actions matched. The actions diverged at command six, before the key touched either obstacle. One path never touched a gate and the other reached 4.8054 N. [Both passed at both steps and neither passed on the swapped geometry](trials/key-no-rgb-001/cross-replay.json). These two results alone cannot distinguish successful guesses from feedback-driven choices.

[Direct servo on the narrow pair](trials/key-precision-servo-001/) solved **1/2** and scored zero for the pair. Both keys cleared both gates without contact. On seed 20 the handle moved from Y = 133.0 mm before opening to 130.7 mm after withdrawal, outside the 2.4 mm tolerance around Y = 134 mm. Astra stopped after 23 commands. Seed 21 finished at Y = 133.8 mm after 20 commands. [The same verdicts held at 0.5 ms](trials/key-precision-servo-001/cross-replay.json). Every swapped replay hit the gate contact limit.

```bash
python -m tools.check_keyhole --start 8 --pairs 8 --out runs/key-mujoco.jsonl
python -m tools.check_keyhole --renderer cycles --start 20 --pairs 2 --out runs/key-cycles.jsonl
python -m tools.check_keyhole --start 8 --pairs 4 --controls center --out runs/key-center.jsonl
python tools/check_socket_transfer.py docs/research/trials/key-joints-001 --out runs/key-replay.json
```

### Quarter-turn key

The [offset key](../../tasks/lab/#quarter-turn-key) makes translation alone insufficient for the level 3 reference path. A 36 × 24 × 10 mm flange fits the 42 × 30 mm entrance. Two 8 mm thick gates centered 36 mm apart leave 28 mm for the height change. A quarter turn puts the short side across this gap. It also rotates a 5 mm offset from the stem. The controller must compensate in Y during insertion and in X while crossing. The original orientation is required at the finish. The scorer watches the physical crossings, contact load, pose and final support. It accepts either direction of rotation.

Seeds 128–143 form four groups. In each group, the low bit changes the gate order and the next bit reverses the flange offset. The initial text and public joint grid agree within the group. The [public controller](../../examples/turn_key.py) lifts first, locates the flange edge in the oblique image and estimates both gate positions from the low front image. It then sends numeric angles using the public calibration grid. Each full trajectory uses 17 commands out of 25.

| Level 3 | Both views correct | Replace oblique image only | Replace front image only |
| --- | --- | --- | --- |
| [Cycles 128–131](trials/key-turn/cycles.jsonl) | 4/4 | 0/4 | 0/4 |
| [MuJoCo 132–143](trials/key-turn/mujoco.jsonl) | 12/12 | 0/12 | 0/12 |

These are [camera interventions](../../tools/check_turn_views.py) on the calibrated policy. All 16 wrong flange images caused grip overload on insertion. All 16 wrong gate images exceeded the gate contact budget. All outcomes repeated at the finer step. The two views arrive at the same time. This tests orientation and spatial planning. It cannot establish that the policy remembers an earlier observation.

The [independent physical audit](trials/key-turn/physics.jsonl) tracks the actual flange and stem separately. It replays private numeric reference commands at 1 and 0.5 ms. All 32 reference runs passed and held for another 250 ms. None hit a gate. In ten runs, the stem rubbed the slot, with up to 3.85 N normal load and 0.019 mm modeled overlap. The smallest measured clearance at the height change was 1.152 mm. The largest final position error was 1.303 mm on a single axis.

The [first approach on 133](trials/key-turn/high-approach.jsonl) passed with just 0.011 mm of clearance on entry at 1 ms. The arm interpolates in joint space, so a long downward move can drift sideways. Lowering the private approach from Z = 212 to 196 mm shortened that stroke and raised minimum entry clearance across the audit to 0.970 mm. This adjustment affects only the private feasibility path.

Six seeds were also replayed at both steps with each of four changes. Omitting the turn, reversing the offset correction and taking the wrong gate first each caused 12/12 contact failures. Omitting the return rotation cleared the gates but failed all 12 final orientation checks. These are trajectory controls, separate from model scores.

The wider 38° oblique view keeps the full handle and flange in frame after lift. Metal post collars, exposed edges and grip hardware appear in both renders and have no collision or mass. On [square-key seeds 64–67](trials/key-turn/square.jsonl) the existing front-view controller solved 4/4 and the opposite gate images yielded 0/4 at both steps. Across all three levels the [reference states](trials/key-turn/parity.jsonl) matched the unadorned rig at each of 215,040 integration steps. The regular tabletop grain and clean uniform lighting remain conspicuous. We have no matched footage from a physical jig.

```bash
python -m tools.check_keyhole --renderer cycles --start 64 --pairs 2 --out runs/square-key.jsonl
python tools/check_key_finish.py --out runs/key-hardware.jsonl
python -m tools.check_turn_views --renderer cycles --start 128 --save runs/turn-images --out runs/turn-cycles.jsonl
python -m tools.check_turn_views --start 132 --groups 3 --out runs/turn-mujoco.jsonl
python tools/check_turn_physics.py --out runs/turn-physics.jsonl
python tools/check_turn_physics.py --high-approach --out runs/turn-original.jsonl
```

### Why did Astra miss after both turns?

On the [first two quarter-turn trials](trials/key-turn-servo-001/summary.json), Astra received the three Cycles images, a local Jacobian and measured joint and finger feedback. It set seven angles, aperture and duration directly. Neither run used an IK grid. Both crossed both gates at close to 90° without touching them. [129](trials/key-turn-servo-001/keyhole-track-0129/episode.json) finished in 19 commands. [128](trials/key-turn-servo-001/keyhole-track-0128/episode.json) stopped after 24 with the key upright and fully supported, 0.144 mm outside the Y tolerance. This gives one success in two episodes and zero complete pairs. At both 1 and 0.5 ms, [swapping the two command sequences](trials/key-turn-servo-001/cross-replay.json) hit the gate contact limit in both directions.

The [release audit](trials/key-turn/release.json) tracked the handle and the bottom of the stem independently. At command 22 the handle was 0.092 mm past the target. A 1.311° lean added another 2.334 mm at the foot. The foot then moved just 0.118 mm as the fingers opened. Final Y errors at 1, 0.5, 0.25 and 0.125 ms were 2.544, 2.524, 2.514 and 2.509 mm. The tolerance was 2.4 mm throughout. Opposite joint corrections of at most 1 mrad on commands 22–23 produced 2.224 and 2.864 mm errors at 1 ms.

The simulator itself affects this result. In a [stationary test](trials/key-turn/hold.json), freezing the arm targets after pickup for 30 seconds increased relative roll from 0.079° to 1.075° before entering the fixture. Two passive ballast distributions with identical centered mass and collision shapes but different inertia tensors reached 0.981° and 0.003°. With MuJoCo's `diagexact` disabled, both reached 0.003°. Increasing `impratio` from 10 to 100 for the original key reduced the final Y error to 0.695 mm and flipped the outcome. These are sensitivity tests. The official result retains the original contact settings. A physical grasp-and-hold measurement is needed to choose among the models.

```bash
reasoning-bench replay docs/research/trials/key-turn-servo-001
python tools/check_key_release.py --out runs/key-release.json
python tools/check_key_release.py --hold --out runs/key-static.json
```

### Enclosed key

Seeds 160–175 reuse the four quarter-turn layouts with the gate centers fixed at ±18 mm. Within each quartet the flange offset changes independently of gate order. After the fifth command, the [comparison controller](../../examples/feel_key.py) measures the offset in one oblique image. On command nine it probes low, before turning the key. If the flange meets the sill, the difference between the two pad normal forces exceeds 0.1 N. It backs out, adjusts height and rotates to pass both gates.

The [housing](../../tasks/lab/key_enclosure.py) adds four physical walls. Walls alone left an optical shortcut. On 164 and 165, changing only gate order changed 389 pixels in the MuJoCo lift image. In Cycles, indirect illumination differed even on layouts where the internal surfaces were out of sight. Both renderers now exclude the sill and header from the optical scene. Both remain in the physics model. This controlled occlusion leaves open how much a real enclosure would reveal.

A second shortcut came from proprioception. After a fixed lift the reported tool height of 211.77 or 211.78 mm predicted the offset. The updated sensor model derives all position and orientation readings and the Jacobian from the same rounded joint angles. It applies the same precision to past observations. The [intervention tool](../../tools/check_feel_key.py) compares both public request formats through pickup across all four offsets and orders. Between the two orders it also checks requests, scene exports and commands through the approach, with exact image comparisons at reset and after commands 5 and 8.

| Level 3 | Matched observations | Swap lift photo | Swap pad reading | Ignore pad reading |
| --- | --- | --- | --- | --- |
| [Cycles 160–163](trials/key-feel/cycles.jsonl) | 4/4 | 0/4 | 0/4 | 2/4 |
| [MuJoCo 164–175](trials/key-feel/mujoco.jsonl) | 12/12 | 0/12 | 0/12 | 6/12 |

The table gives episodes solved by the public grid controller at 1 ms. Replaying all 64 command streams at 0.5 ms reproduced every outcome. The matched controller saw a pad difference of 0.16–0.43 N on a sill and 0.00 N beneath a header. Maximum matched gate load was 2.324 N and cumulative impulse reached 0.2564 N s. Every swapped image produced an overload before a new force reading was needed. Swapping only the measured normal pair produced a gate limit on every trial. Ignoring touch solved zero complete pairs. These interventions show which signals this controller uses. A different actor could detect the collision using post-contact joint deflection.

In the [first direct servo trial](trials/key-feel-servo-001/summary.json), Astra solved 0/2 with the original high-resolution proprioception and a single Cycles view. [160](trials/key-feel-servo-001/keyhole-track-0160/episode.json) exceeded 0.5 N s at the first header on action 14. [161](trials/key-feel-servo-001/keyhole-track-0161/episode.json) overloaded the hand on action 9 before crossing either gate. [Both failures repeated](trials/key-feel-servo-001/cross-replay.json) with the integration step halved. This pilot predates the encoder change and is kept separately from subsequent runs.

```bash
python -m tools.check_feel_key --renderer cycles --start 160 --save runs/feel-images --out runs/feel-cycles.jsonl
python -m tools.check_feel_key --start 164 --groups 3 --out runs/feel-mujoco.jsonl
reasoning-bench replay docs/research/trials/key-feel-servo-001
```

With the new encoder profile, [Astra's second attempt](trials/key-feel-servo-002/summary.json) also solved 0/2. On [160](trials/key-feel-servo-002/keyhole-track-0160/episode.json) it reached the gate impulse limit on command 16. On [161](trials/key-feel-servo-002/keyhole-track-0161/episode.json) it exceeded the hand load limit on command 7 before making gate contact. Both outcomes [survived timestep refinement](trials/key-feel-servo-002/cross-replay.json). These are repeated attempts on one physical pair. They cannot establish a general model success rate.

### Missed contacts and sensor timing

The [contact audit](trials/key-feel/contacts.json) replays the pilot commands on both gate orders at 1 and 0.5 ms. On 160, command 10 brushed the underside gate for 8.0 and 8.5 ms. By the time the arm settled, this contact had disappeared from the last 100 ms of pad readings. The largest left/right difference between simultaneous 10 ms means was 2.290 and 2.888 N. Replaying the same motion under the opposite order gave 0.275 and 0.445 N. A scrape against the roof also produced a transient. The signal alone cannot identify a gate.

On 161, the requested 18 mm aperture saturated both finger actuators. Before insertion, the tool reached approximately X = −63 mm while the foot was at −69.87 mm. Changing the grip command to 34 mm moved the foot to −62.94 mm and avoided overload at both integration steps. This control ended after insertion. It did not solve the episode.

**Seeds 192–207 repeat the physical conditions of 160–175.** These repeats test a sensor change and add no new layouts to the count. The `key-transient-v1` profile returns the signed pair of downward pad readings in the 10 ms window with the greatest absolute left/right difference. It reports zeros below 0.5 N. That threshold was chosen after examining the pilot contacts. Forces use only the fingertip contact histories. The actor still has to wait for the command batch to end before reading them.

In [128 replays across the two integration steps](trials/key-feel/transient.jsonl), the original grid controller ignored the new channel. Every action digest, outcome, crossing count, peak gate force and gate impulse matched the corresponding 160–175 result. This checks that the new measurement is passive.

The [calibration sweep](trials/key-feel/calibration.jsonl) shifts the MuJoCo camera along its right axis from −5 to +5 mm in 1 mm steps at two flange offsets. With a fixed image location the detector read 10/22 correctly and abstained on 12. Comparing the foot to its shaft gave 22/22. Separately, moving the ninth command by −0.05, 0 or +0.05 mm along the approach produced 46/48 successful full episodes with the original policy. On the shallow probe, seeds 161 and 163 exceeded the gate limit later in the crossing. Adding 1 mm to entry Y and probing 0.08 mm farther gave 48/48. Both corrections were fitted on these fixtures. These numbers characterize sensitivity on a calibrated simulator. They provide no independent hardware validation.

```bash
python tools/check_key_probe.py --out runs/feel-contacts.json
python -m tools.check_feel_calibration --complete --out runs/feel-calibration.jsonl
python -m tools.check_feel_key --start 192 --groups 4 --out runs/feel-fast.jsonl
```

### Astra with the 10 ms pressure signal

The [first direct joint trial with the extra channel](trials/key-feel-servo-003/) used 27 model calls and solved **0/2**. On 192 the gripper overloaded before insertion (128.36 N peak). On 193 the key crossed both gates at 1 ms. The next requested aperture was 1100 mm, outside the permitted 0–79 mm. The runner rejected command 23 before executing it. [Fixed-command replay](trials/key-feel-servo-003/cross-replay.json) hit the gate limit on the opposite layout at 1 ms. Both layouts overloaded before either crossing at 0.5 ms. These trials cannot isolate the effect of the sensor change.

The [offline diagnosis](trials/key-feel/rejection.json) reproduced the rejected command and all 22 earlier states. Keeping the last valid aperture of 26 mm on that command would finish at 1 ms, with a jaw speed of 0.222 m/s against a 0.20 m/s rating. At 0.5, 0.25 and 0.125 ms the stem jammed against opposite edges of the roof on command 15. The left jaw travelled about **3.52 mm beyond its modeled limit**. At command 8 the combined opening rounded to 39.9 mm at all four steps, hiding a shift in the grasp center. The simulation needs a check of jaw coupling and compliance before these runs can support a hardware claim. The edited command contributes no score.

```bash
reasoning-bench replay docs/research/trials/key-feel-servo-003
python tools/check_key_transient.py --out runs/rejection.json
```

### Panda finger linkage

The [Panda URDF](../../reasoning_bench/assets/panda/panda.urdf) specifies a 1:1 mimic relationship between the two finger joints. The original implementation drove both slides to the same target independently. When one finger saturated under contact, the grasp could shift several millimetres even though the total aperture appeared correct.

**Seeds 224–239 repeat 192–207** with a compliant MuJoCo joint equality and firmer end stops on both slides. The original motors, limits, camera, contact sensors and gate order are retained. The [fixed-wrist test](trials/key-feel/coupling-audit.json) commands a 79 mm aperture and ramps an outward force on one slide to 10 N. At 1 and 0.5 ms the loaded slide settled 0.921 mm beyond the stop with independent fingers and 0.0094 mm beyond it with the linkage and stronger limits.

We replayed the accepted commands from 193 on 225. At both integration steps the same sequence reached command 18 and exceeded the gate limit. The largest left/right difference fell below 0.055 mm with no observed overtravel. **The peak gate force still changed from 20.31 N to 13.61 N** when the integration step halved. Both the reference and the previously successful Astra trajectory from seed 129 succeeded at both steps on 193 and 225. These are frozen-command diagnostics. The physical compliance of a real gripper remains unmeasured.

The [128 sensor interventions](trials/key-feel/coupled.jsonl) used the same scripted joint controller on all 16 linked configurations. At each step size the calibrated inputs produced 16/16 successes. Replacing the offset image with its opposite triggered 16 overloads, and swapping the fingertip readings triggered 16 gate failures. Ignoring touch yielded 8/16. All command hashes matched the corresponding independent-finger study. The grid controller has access to predefined joint configurations, unlike the direct servo agent.

The [coupled-finger Astra trial](trials/key-feel-servo-004/) used direct Panda joints, Cycles RGB and the fingertip channel. On 224 the agent crossed both gates and released the key after 16 calls and 25 joint commands. On 225 it overloaded after seven calls and nine commands, peaking at 115.4 N. **One episode passed and the pair scored zero.** [Replay at 1 and 0.5 ms](trials/key-feel-servo-004/cross-replay.json) reproduced both verdicts. The successful commands hit the gate limit on 225 at both integration steps, with zero crossings. This checks sensitivity to the configuration. The agent chose different actions in each episode, so these two recordings alone cannot establish how it used touch.

```bash
python tools/check_key_coupling.py --out runs/key-coupling.json
python -m tools.check_feel_key --start 224 --groups 4 --out runs/coupled.jsonl
```

## Marble Maze without ball coordinates

The [camera-only condition](../../tasks/marble_maze/#tracking-without-ball-coordinates) removes ball coordinates, velocity and nearest-cell feedback, including from earlier results in the model's context. Each model call with images receives the latest three 20 Hz exposures when available. It still gets arm and tray measurements. This is a timed tilt experiment with inverse kinematics underneath. The model picks absolute roll, pitch and duration, including when to brake.

### Can the agent see around a cover?

The [optical comparison](trials/marble-camera/verification.json) found identical positions and velocities across 105 simulation steps with the old and new lighting. It compared 11 hard-cover layout pairs at five static angles and two hidden ball positions under each of four covers at the same angles. **All 75 image comparisons were pixel-identical.** Moving an uncovered ball changed 870 pixels. This check covers the sampled static poses. Dynamic contacts can reveal a hidden wall. The archive includes [three policy PNGs](trials/marble-camera/verification-samples/) from the 19 samples generated by the command below. Shadows still have hard edges and the camera has no measured lens or noise calibration.

The [sensor audit](trials/marble-camera/sensors.json) found that six-decimal arm and load values could distinguish all 34 hypothetical starting cells on precision 0A. Rounded sensors leave three distinguishable readings immediately after pickup at tick 26 and one after a level hold through tick 36. The shared agent uses the latter, charging the full 1.8 s. A low-level policy observing every 50 ms could still distinguish 20 histories in this synthetic experiment. On the actual 40 precision pairs the two variants start at the same cell. The 37 samples through the lift matched within every pair even before rounding.

Free fall gave 9.81 m/s² at both 1 and 0.5 ms. On the two arms a 0.1° pitch command moved the ball −0.007, +0.339 and +3.294 mm along X after 50, 250 and 750 ms. At approximately 0.52 mm per pixel, motion in the first quarter second can be hard to see even though the ball accelerates. The fixed-slope rig measured about 95.4% of ideal rolling acceleration at 0.1°. Hardware friction and camera timing remain unmeasured.

### Panel lighting

The [optional panel](../../tasks/marble_maze/#softer-shadows-in-the-policy-camera) approximates a 64 mm square light 800 mm above the work surface. The [optical audit](trials/marble-panel/verification.json) measures the 10–90% transition perpendicular to the upper tray edge. After lift it widened from 0.77 to 17.57 px against 17.64 px predicted for that geometry. In a second pose with medium covers it widened from 1.26 to 16.30 px against 16.76 px predicted. The first pair of unedited exposures is archived. The other three samples can be regenerated below.

Full MuJoCo integration states matched after all 70 paired steps. No pixels changed across 55 hard-cover gate comparisons or 20 hidden ball comparisons. Moving an uncovered ball changed 884 pixels. These are checks on selected static poses. Averaging already clipped RGB cannot recover highlights. The assumed light dimensions, hard edges on the covers and ideal orthographic projection still need comparison to a photographed rig.

```bash
python tools/check_panel_light.py --out runs/verification.json
reasoning-bench replay docs/research/trials/marble-panel-001
```

The [camera-only visual controller under panel lighting](trials/marble-panel-001/) completed both simple-cover variants on 0, in 182 and 212 actions. Both action traces replayed successfully. This confirms end-to-end operation on the same pair used during development.

### Following the ball through a turn

The [visual controller](../../examples/see_marble.py) registers the board from its four corner screws and estimates the ball's motion from the visible orange surface. It predicts through a short cover and replans after a blocked approach. On three selected examples (0 and 364 from dev, 53 from test), its [live results](trials/marble-camera/final.jsonl) were 6/6 without a cover, [4/6 with a simple cover](trials/marble-camera-simple/) and 0/6 with a medium cover. Only one simple pair passed both variants. On 0B it predicted 20 frames and replanned once. With medium covers it could find no visible route and declined all six before pickup. In the [reset-image control](trials/marble-camera/frozen.jsonl), both uncovered episodes of seed 0 ran out of control steps. This tests this controller's dependence on feedback. Seed 53 has been used for development in these experiments and should be excluded from independent test claims for these controllers.

```bash
python tools/check_marble_optics.py --out runs/verification.json
python tools/check_marble_sensors.py --out runs/sensors.json
python -m tools.check_see_marble --out runs/visible.jsonl
python -m tools.check_see_marble --seeds 0 --occlusion none --freeze --out runs/frozen.jsonl
reasoning-bench replay docs/research/trials/marble-camera-simple
```

### Astra on the simple cover

The [first camera-only Astra run](trials/marble-camera-astra-001/) solved **one episode out of two** on seed 0. The pair score was zero. In A, 28 decisions and 175 control ticks brought the ball to rest 1.99 mm from the target for 400 ms. In B, the 32-call limit ended the attempt after 260 ticks, 13 s of simulated motion. The ball was still 142.27 mm away. This was an inference budget cutoff. The arms still held the tray and the simulation had 340 ticks remaining.

The [request audit](trials/marble-camera-astra-001/audit.json) replayed all 60 decisions offline. It matched the measurements, history, available tools, 176 timestamped exposures (173 distinct PNGs), actions and outcomes. Only the digests are archived for the images. Exact PNG comparison requires a matching renderer and encoder. The audit checks the records and cannot authenticate the service behind the model ID.

```bash
reasoning-bench replay docs/research/trials/marble-camera-astra-001
python -m tools.check_marble_agent docs/research/trials/marble-camera-astra-001
```

### Does a different picture actually change the command?

The [first covered-turn heuristic](trials/marble-camera/prior-medium.jsonl) failed both medium variants of 364. The [revised controller](../../examples/covered_marble.py) guesses a passage near the pit, integrates tilt while blind and backs out of blocked entrances. Its route assumptions and effective drag parameters were fitted after inspecting rollouts. It [solved the calibration pair](trials/marble-camera/calibrated.jsonl) in 199 and 427 actions. The second needed two replans and 96 predicted frames. A reset image with live tilt failed both. Replaying the successful commands on the opposite maze led to a fall in one direction and a final error of 145.7 mm in the other.

Both layouts produced identical reset images. The [image exchange experiment](trials/marble-camera/prefix-364.json) found the first pixel difference at step 80 and the first different action at 81. Grasp and tray readings available to this controller were still equal. Exchanging only the image streams exchanged the normalized roll commands (0.264439 and 0.024609). The control ends there, before subsequent images would depend on incompatible motions.

**The calibrated heuristic failed all [six transfer episodes](trials/marble-camera/transfer.jsonl)** on 0, 53 and 401. On each pair it exhausted the budget without ever reaching a point at which the two camera streams diverged. The correct exit cannot be inferred by simply waiting there.

```bash
python -m tools.check_covered_marble --out runs/covered-study --seeds 364
python -m tools.check_covered_marble --out runs/covered-transfer --seeds 0 53 401 --conditions live
```

The [medium-cover Astra pilot](trials/marble-camera-astra-002/) on seed 364 used a 72-call ceiling. Both attempts picked up the board and used all 600 actions (30 simulated seconds). B ended 135.3 mm from the target after 71 calls and A ended 61.9 mm away after 72. [Offline verification](trials/marble-camera-astra-002/audit.json) reproduced the requests, 425 image exposures, actions and both failures. The calibrated script above received feedback at 20 Hz. Comparing it to the agent requires accounting for both calibration and observation frequency.

## Runoff

The [two-arm tray](../../tasks/marble_maze/#runoff) keeps the precision maze routes. At a narrow side exit the floor now ends 12 mm beyond the turn center. Every overshoot opening is 24 mm wide and 30 mm long. The two gate orders share all the cuts. A trajectory can fail by physically falling through the deck even when the controller knows the route. We kept the assumed tray mass and inertia, the 3 g marble, gravity, time budget and 400 ms goal hold fixed. The deck mass distribution has yet to be measured on a physical tray.

### Can the marble bounce off every rail?

The [impact audit](trials/runoff/audit.json) replayed Astra's earlier simple-cover precision run on the original deck. Its successful 0A used 18 cell transitions along a route with 12 required transitions. We counted 18 impacts on 0A and 21 on 0B with incoming normal speed at least 100 mm/s, separated by more than 10 ms. The local visual controller recorded zero on both. This diagnostic has no effect on the score.

In the original geometry one rail tip and a wall could contact the same point on the ball. We counted 50 and 59 integration steps with such repeated contact positions at 1 ms. [Runoff partitions the same occupied volume](../../tasks/marble_maze/rails.py) into disjoint collision boxes. The rendered walls retain their original segmentation, including under covers. On the original precision deck with only the collision partition changed, the repeated contacts dropped to zero on all four archived trajectories. Astra's frozen 0A commands then missed by 46.79 mm. At 0.5 ms even the previously successful visual command streams missed the target. Giving that controller [fresh RGB at each step](trials/runoff/feedback.json) solved both precision layouts at 0.5 ms on both rail geometries. The published model scores stay unchanged.

### Tilt schedules with a known route

These runs use the solid marble. Both pulse schedules receive the full route. They can use measured feedback for up to two seconds at the goal after the final pulse. Neither uses feedback to steer around corners.

| Controller | [Dev solved](trials/runoff/dev.csv) | [Test solved](trials/runoff/test.csv) | Test falls |
| --- | ---: | ---: | ---: |
| Full tilt for 750 ms per straight corridor | 0/20 | 0/60 | 60 |
| Full tilt timed by corridor length at exposed turns | 1/20 | 0/60 | 56 |
| Privileged reference braking from measured position and velocity | 20/20 | 60/60 | 0 |

The one timed success on 833B required final feedback. Four timed test traces ended without a fall or a hold. This comparison tests two specific schedules. It leaves open whether another fixed policy can solve both variants.

### Two marbles that look alike

For `--ball paired`, each seed selects one of its two Runoff routes. Both runs use that route with different rolling inertia. The ratio of inertia to mass times radius squared is 0.4 for the solid sphere and about 0.5511 for the shell. The policy sees the same initial camera image and robot readings. The evaluator stores the construction in the episode log after the attempt.

The [inertia audit](trials/runoff/inertia.json) separately tested **both** routes of seed 0 at 1 and 0.5 ms. At each resolution, continuous feedback and same-construction replay succeeded on all four combinations. Swapping the two marble command streams within each layout failed all four times at each resolution. Replaying a successful 1 ms trace at 0.5 ms on its original marble worked only once in four attempts. The servo and its filters stayed at 1 kHz. Report closed-loop outcomes and numerical sensitivity separately.

### Learning from failures on the camera input

The [first RGB implementation](trials/runoff/attempts.jsonl) mistook the near red rim for a blocked turn. Separating orange from red and inspecting only the center of each cell exposed a second problem. Long approaches left too little room to stop. The [updated controller](../../examples/runoff_marble.py) brakes one cell ahead of exposed turns and can attempt a two-cell blind crossing after visible routes fail. It completed [12/12 development episodes](trials/runoff/results.jsonl) on 0, 364 and 401, including six under simple covers. On 364B it replanned once and predicted 32 observations while the ball was hidden. [The panel-lit replay](trials/runoff-panel-001/) uses the simple cover on seed 0.

On the [ten uncovered development pairs](trials/runoff-twins-001/) the camera-only controller solved 20/20. [Exchanging the action sequences](trials/runoff-twins-001/cross.json) produced 15 physical falls and five misses even after allowing an extra two seconds level. Reset RGB matched within every pair. In this experiment the first pixel difference was at step 5, and the first command difference was at step 18. Public numerical measurements matched up to that decision. These differences can be smaller than a pixel of ball motion and may depend on rendering precision.

```bash
python -m tools.check_marble_impacts --out runs/impacts.json
python -m tools.check_marble_impacts --feedback --out runs/feedback.json
python -m tools.check_marble_control --maze runoff --split test --jobs 3
python -m tools.check_runoff_inertia --out runs/inertia.json --seeds 0
reasoning-bench replay docs/research/trials/runoff-twins-001
python -m tools.check_runoff_twins docs/research/trials/runoff-twins-001 --out runs/cross.json
reasoning-bench replay docs/research/trials/runoff-panel-001 --case mr-0000-B --video runs/runoff.mp4
```

### Transfer under a cover

We [froze both controller files](trials/runoff/frozen.json) before the [simple-cover test split](trials/runoff-twins-002/). The camera controller solved **47/60 episodes and 22/30 pairs**. It solved 24 solid and 23 hollow marbles. Eight attempts stopped early on the same four boards for both constructions (1669, 1930, 3656 and 4123). Five more used all 600 commands. All 60 results replayed. Excluding seed 53 used during earlier camera development leaves **46/58 episodes and 22/29 pairs**. The different layouts prevent attributing the change from the uncovered development run solely to occlusion.

The [visibility diagnostic](trials/runoff-twins-002/visibility.json) reproduced all 1,987 actions of those eight stops. Each controller gave up after 51 consecutive unreliable observations. We then let a separate camera supply only the marble centroid when the public view was unreliable. The initial route, cover in the public view and dynamics were unchanged. The first substituted centroid changed the action in all eight attempts. **All eight still failed** after 600 commands. Over the final 20 commands each tracker kept one target and estimated less than 0.06 mm of motion. The blocked-path check in the frozen policy runs only when the target itself is under the cover. Here the targets lay beyond it. This diagnostic uses extra information and earns no score.

Run `python -m tools.check_runoff_visibility docs/research/trials/runoff-twins-002 --out runs/visibility.json` on a matching OpenGL backend.

The [recovery policy](../../examples/recover_marble.py) remembers the visible entrance. After 40 consecutive unreliable readings it briefly levels the tray and pulls the marble back along that entrance. If it sees the ball again it removes the suspected exit from its graph and tries another route. If this disconnects the goal it restores the edge for a bounded retry. The policy uses the public RGB and tray readings throughout.

On the [same 60 episodes](trials/runoff-recovery-001/) it improved from **47 to 55 successes** and from **22 to 26 successful pairs**. All eight early stops became successes. The other 52 action histories were unchanged, including five failures at the 600-action limit. All 60 replays matched. We calibrated on 1669 and 1930, then [froze the policy](trials/runoff-recovery-001/interventions.json) before trying 3656 and 4123. Those two layouts shared the same local entry and failed exit as 1930. The study selected known failures and used the public test split for development. It measures recovery on these layouts only.

```bash
PYTHONPATH=. reasoning-bench run --task marble-maze --robot so101 --maze runoff \
  --camera-only --policy examples/recover_marble.py:Policy \
  --occlusion simple --ball paired --split test --out runs/recovery
reasoning-bench replay docs/research/trials/runoff-recovery-001
```

### Agent under panel lighting

On the [uncovered seed 0 pair](trials/runoff-astra-001/), Astra picked up both trays. The solid marble fell through an opening after 51 actions (2.549 s), the hollow one after 91 actions (4.546 s). These were physical failures after 4 and 14 calls respectively, well within the 72-call allowance. [The audit](trials/runoff-astra-001/audit.json) verified all 18 decisions and 50 saved image exposures. The agent issued pickup and tilt commands through the assisted interface. Two trajectories cannot isolate the effect of inertia because the agent chose different initial tilts.

### Direct SO-101 joints

[The servo track](../../tasks/marble_maze/#direct-joint-control) begins with both grippers aligned at home. The policy engages two independent couplings and sends ten joint increments each tick. The tests replace the IK entry points with exceptions through reset, lift and steering. The policy receives encoder-derived forward Jacobians. It must choose all motor targets itself.

The [calibrated visual controller](../../examples/servo_marble.py) solved [20/20 uncovered development episodes](trials/joint-runoff-001/) in 289–335 actions with no rail contacts. Final errors ranged from 0.108 to 0.833 mm. All 20 episodes replayed. The [video](../../tasks/marble_maze/servo.mp4) shows the hollow marble on seed 0. Fixed combinations of shoulder, elbow and wrist increments reduce lateral translation while the tray tips. The controller brakes at every cell.

The same controller solved the [uncovered test split](trials/joint-runoff-002/) in all 60 episodes, including 58/58 when excluding seed 53 used in earlier camera development. All 60 replays matched. This ceiling result limits what the clear board can establish about reasoning. A controller with a calibrated motion model and an image of the visible route can solve these cases. Use the covered trials to study decisions with incomplete information, keeping track of which seeds informed controller development.

The [paired replay](trials/joint-runoff-001/cross.json) exchanged joint commands between solid and hollow marbles on identical boards. **All 20 failed** even with an extra two seconds holding the final motor targets. Eighteen fell through physical openings. Initial images matched for every pair. The first pixel differences occurred at tick 1 and the first action differences at tick 29. All other public readings agreed through that decision. This shows why the feedback matters to this controller. It does not show that the controller explicitly estimates inertia.

The [fixture audit](trials/joint-runoff-001/fixture.json) independently mapped MuJoCo constraint forces to forces and moments at each handle. A symmetric lift reached 63.98 mm. Opposing shoulder motions produced 4.43 N on a handle while the sensor reported only 0.91 N vertically. Twisting both wrists exceeded the 0.18 N·m moment budget at just 1.44 N. Both failures repeated at 0.5 ms. A **single delayed latch** at 300 ms also exceeded 4 N as the two constraints loaded against each other. Engaging both together succeeded. Treat these limits as simulator checks. Finger motion, frictional retention, motor heating and real holding strength remain uncalibrated.

```bash
reasoning-bench replay docs/research/trials/joint-runoff-001
python -m tools.check_runoff_twins docs/research/trials/joint-runoff-001 --out runs/servo-cross.json
python -m tools.check_servo_fixture --out runs/fixture.json --raw runs/loads.npz
```

The [first direct motor Astra pair](trials/joint-astra-001/) used the panel light and the overhead view. Both attempts engaged the couplings and lifted the tray. After 15 calls each, both exceeded the **15 mm lateral travel** limit. The [terminal displacements](trials/joint-astra-001/workspace.json) were 15.015 and 15.032 mm in opposite directions along the workbench. The earlier assisted attempts ended in drops. [Offline replay](trials/joint-astra-001/audit.json) verified 30 decisions, 86 image exposures and the two failures. The harness provides a forward Jacobian and encoder readings. It does not expose ground-truth lateral tray displacement.

### Contact stand

The [optional support](../../tasks/marble_maze/support.py) disables the stand restraint before the first physics step. The [load audit](trials/contact-runoff-001/support.json) measured 1.795 N total upward reaction and 0.044 mm of compression at 2 s. The two rails exerted no load after lift. With a 300 ms delay between grips, the peak fell from 4.51 N on the fixed stand to 2.45 N on the rails. The grip couplings are still idealized. Rail friction and compliance need physical calibration.

Both fixtures can lose alignment if commanded to idle with grips open for 4.1 simulated seconds. The passive wrist pivots carry mass above their axes. Thinking time between commands does not advance physics. Test the wrist suspension against hardware before changing its stiffness.

```bash
python -m tools.check_marble_support --out runs/support.json --raw runs/support.npz
reasoning-bench replay docs/research/trials/contact-runoff-001
```

The [development controller](trials/contact-runoff-001/) solved 20/20 episodes with the optional stand and wrist sensors. All 20 replayed. That controller ignores wrist loads. Its score checks that the fixture remains usable.

On the original stand, [Astra with the new wrist readings](trials/joint-astra-003/) solved **1/2 episodes and 0/1 pairs**. The solid marble trial exceeded 0.18 N·m after 41 commands. On the hollow marble, the agent reached the target in 170 commands and held for 400 ms. [All 45 decisions and 131 exposures](trials/joint-astra-003/audit.json) replayed. The [same commands at half the timestep](trials/joint-astra-003/refined.json) missed by 84.47 mm on the hollow marble. Both swapped sequences fell through at both resolutions. The nominal success is sensitive to simulation timing. Replaying a fixed trajectory gives no measure of how the agent would adapt to fresh observations at 0.5 ms.

### Covered Spring Latch

Can the Panda find an unseen channel by touch? Three identical covers conceal slots that require 18, 24 or 12 mm of cap depression. A second triplet uses 13, 17 and 23 mm. The actor has 12 commands. The first three commands of the calibrated controller yield identical public feedback on the original triplet. Its fourth command pushes against the lip. The controller compares the summed finger loads before and after the push, backs off if blocked and probes deeper.

| Controller | Original timestep (2 ms) | Half timestep (1 ms) |
| --- | --- | --- |
| [Fingertip feedback](trials/keeper-public-001/) | 6/6 | 6/6 |
| Each of three fixed depths | 2/6 | 2/6 |
| Reversed feedback | 0/6 | 0/6 |
| Excess depression | 2/6 | 2/6 |

The [privileged reachability check](trials/keeper-reference-001/) solved all six at 2 ms. The public controller uses offline joint calibration. It makes no IK calls during the trial. Replaying its [frozen joint commands](trials/keeper-public-001/transfer.json) succeeded on 6/6 matching channels and 0/12 other channels within each triplet at both timesteps. These comparisons cover specific sequences. A different fixed strategy may still succeed.

The [force controls](trials/keeper-public-001/controls.jsonl) also expose the classifier's sensitivity. Adding 0.6 N to the post-push reading preserved all six successes. Adding 1.1 N reduced that to two. Subtracting 1.5 N gave two successes at 2 ms and six at 1 ms. The blocked push changed enough to cross the 0.9 N decision threshold after the artificial offset.

[Astra](trials/keeper-astra-001/) received matching reset images and issued 7, 1 and 2 commands on seeds 128–130. All three nominal runs ended in overload. The [contact breakdown](trials/keeper-astra-001/transfer.json) shows that the last two hit the housing. The first pressed the rubber cap past its nominal stop. At 1 ms its peak fell from 201 to 52 N and the commands ran out with the latch unseated. Count that overload as numerically sensitive. Neither force is a hardware measurement.

```bash
python -m tools.check_keeper --out runs/controls.jsonl
python -m tools.check_keeper_trials docs/research/trials/keeper-astra-001 --out runs/keeper-force.json
```

The [second Astra run](trials/keeper-astra-002/) used path-traced Cycles images on shifted seeds 131–133. The three reset PNGs were byte-identical. We kept [one reset image](trials/keeper-astra-002/spring-latch-0131/observation-0-0.png) and every later view, checking all ten hashes against the requests. All three attempts contacted the housing and overloaded after 2, 3 and 5 commands. The [1 ms replay](trials/keeper-astra-002/transfer.json) retained all three overloads. This trial changes both the image renderer and the channel depths. It does not isolate a camera effect.

We repeated the [Cycles run on the original channel heights](trials/keeper-astra-003/). All three trials ended on the second command. Every peak included a housing contact, and [all three overloads persisted](trials/keeper-astra-003/transfer.json) at 1 ms. The two overhead renderers each have zero successes in this small matched comparison. It gives little evidence about tactile inference because contact with the housing often ended the trial before a probe.

#### Does the rubber stop create a false overload?

On seed 128 the plunger hit the lower stop, separated briefly and rebounded into the fingers. The 2 ms solver allowed 1.61 mm of overtravel. Simply stiffening the travel limit reduced the overtravel but left a rebound through the upper stop. We therefore also increased return damping from 5 to 11 N·s/m, near critical damping for the 90 g plunger and 340 N/m spring. This is a design choice pending physical measurements.

| Same seven commands | 2 ms | 1 ms | 0.5 ms | 0.25 ms |
| --- | --- | --- | --- | --- |
| Original peak hand load (N) | 201.33 | 51.94 | 29.94 | 21.62 |
| Damped peak hand load (N) | 40.62 | 40.67 | 40.69 | 40.70 |

The [stop audit](trials/keeper-damped-001/stop.json) includes a stop-only control. With both changes, the cap reaches 27.055 mm and the hand runs out of commands without seating it. The two early housing strikes still overload at every resolution. The [direct tactile controller](trials/keeper-damped-001/) solved all six damped channels on seeds 144–149. Its commands transferred to none of the other channels in each triplet at either 2 or 1 ms. The archived Astra score on the original mechanism stays unchanged.

```bash
python -m tools.check_keeper_stop --out runs/stop.json
```

#### Does Astra use fingertip feedback?

The [oblique camera](trials/keeper-camera/verification.json) looks toward the press from 290 mm in front and 490 mm above the work surface. A 17.69 mm press moved the centre of the orange band down 25 pixels. The three reset renders matched. In a separate [occlusion check](trials/keeper-camera/occlusion.json), the housing blocked 12,000 rays aimed at the concealed lips across all twelve fixtures, even before excluding the internal parts from light transport. This tests that specific viewpoint. It does not validate the optics against a physical camera.

The first [damped Astra trial with pad measurements](trials/keeper-astra-005/) used the original overhead camera, no guard and no IK waypoints. The model solved 144 in five commands and 145 in ten. It exhausted twelve commands on 146. All 24 requested images passed the [archive check](trials/keeper-astra-005/transfer.json). Both successes repeated at 1 ms. The failure became an overload at 1 ms.

The [72 paired comparisons](trials/keeper-astra-005/monitor.json) help distinguish a good guess from a correction. The first successful sequence worked on two of six depths. Its first press happened to fit both. On 145, Astra received 8.1 N of resistance on command six, then pressed about 6 mm deeper. This worked on 145 and 149. Two shallower channels had identical numeric histories through command six and needed a correction in the opposite direction. These observations leave open whether the model could reliably select the next probe.

The optional pad guard interrupted each of nine earlier failed approaches on the original and damped mechanisms at both solver steps. These replays end after the first interruption. No retry is credited. Six successful tactile sequences stayed unchanged at both steps. When we applied the successful 145 commands on 144 and 148, both still overloaded with the guard enabled. Pressing on an already inserted ear can produce a large force within the geometric limits.

| Live Astra run, same damped triplet | 144 | 145 | 146 | Interruptions |
| --- | --- | --- | --- | --- |
| [Overhead, measurements](trials/keeper-astra-005/) | Success | Success | Budget | 0 |
| [Overhead, guard](trials/keeper-astra-006/) | Success | Success | Success | 1 |
| [Workshop, guard](trials/keeper-astra-004/) | Stopped | Success | Success | 0 |

On the overhead guarded run Astra recovered from a cover interruption on 144. Each of the three [recorded sequences](trials/keeper-astra-006/transfer.json) succeeded at its own depth and failed on both other depths at 2 and 1 ms. The two successful [workshop sequences](trials/keeper-astra-004/transfer.json) also retained their successes at 1 ms. The guard never intervened in that run. Each row samples just three agent trajectories. The results cannot separate sampling variation from a camera or guard effect. Both guarded archives keep the common reset and the last image for each episode. We checked all 52 exposures against the local request logs.

```bash
python -m tools.check_pad_monitor --out runs/pad-monitor.json
python -m tools.check_keeper_trials docs/research/trials/keeper-astra-005 --frames --out runs/keeper-check.json
```

We kept the guard, overhead view and model settings for a [shifted triplet](trials/keeper-astra-007/). Astra stopped on 147 and succeeded on 148 and 149. The guard never intervened. We verified all 27 exposures and retained the common reset and three final views. [Replaying the commands](trials/keeper-astra-007/transfer.json) at 2 ms and 1 ms preserved both successes. No sequence worked on either of the other channels in its triplet. This small transfer check leaves open whether Astra inferred the depths.

### Two-stage Spring Latch

The second channel starts only 5 mm after the first one clears the steel ears. The hand must keep pressing while it changes depth. Each 16 mm opening gives a 10 mm ear 3 mm of clearance on either side at the center. The first quartet uses 13 and 23 mm of compression, the second uses 12 and 24 mm in a different order. A fixed front bar and a separate cap with raised edges repeat those eight conditions.

Both the [private witness](trials/double-reference-001/) and a [calibrated direct controller](trials/double-public-001/) solved all eight flat-cap trials. The latter uses fingertip resistance to decide whether to back off and press deeper at each channel. Its [frozen joint commands](trials/double-public-001/transfer.json) succeeded on 8/8 matching cases and 0/24 other cases within the same quartet at each timestep.

An independent search then found a different fixed sequence for **every** cap geometry. The [528 control trials](trials/double-controls.jsonl) execute each full sequence before testing the 250 ms hold. This prevents a final regrip from being skipped on early success. Each entry below gives successes out of eight at 2 ms and 1 ms, respectively.

| Input or strategy | Flat cap | Front bar | Raised edges |
| --- | --- | --- | --- |
| Resistance along Y | 8 / 8 | 8 / 8 | 8 / 8 |
| Normal load only | 8 / 8 | 8 / 8 | 8 / 8 |
| Repeat first decision | 4 / 4 | 4 / 4 | 4 / 4 |
| Reverse both decisions | 0 / 0 | 0 / 0 | 0 / 0 |
| Each of four fixed depth pairs | 2 / 2 | 2 / 2 | 2 / 2 |
| Blind sweep | 8 / 8 | 0 / 0 | 0 / 3 |
| Blind regrip | 8 / 8 | 8 / 8 | 3 / 3 |
| Blind rim press | 4 / 4 | 0 / 0 | 8 / 8 |

On the flat cap a blocked first push leaves the slider where a second, deeper sweep can catch it. The bar obstructs that sweep, but a second pickup works. On the raised cap the attacker presses the tops of the moving edges themselves. The rim path was adjusted after overshooting seed 177. These are fitted counterexamples. A high score alone cannot establish that the policy used feedback.

The tactile controller needed 8–13 commands and reached a maximum 12.94 N at 2 ms. The three successful blind strategies used 17–20 commands and reached 29–30 N on their respective fixtures. The original sweep on the raised edges also shows a numerical problem. On 176, peak load falls from about 122 N to 100 N at the finer step, crossing the 120 N overload limit. Treat that outcome as timestep sensitive.

The [two-camera audit](trials/keeper-camera/stereo.json) checks 150,000 rays over 54 reset scenes including the precision fixtures below. Each ray hit the fixture before the internal lip. Within a fixture type the exported geometry matched at reset and after approach. Replaying [three poses from trial 145](trials/keeper-camera/trial-145.json) left every oblique RGB channel unchanged while adding a front view. The recorded hashes use raw RGB bytes. The base behind the gripper can still obscure its outline, the simulated rubber stays rigid and no physical camera comparison is available.

[Astra with the overhead camera and pad guard](trials/double-astra-001/) solved 161, 162 and 163 in 17, 18 and 14 commands. On 160 it overloaded the cap at 29.5 mm of travel. Both guard interventions occurred on 161. All 58 exposures were checked locally, with the common reset and final views retained here. [Replays at both timesteps](trials/double-astra-001/transfer.json) retained the three successes and one overload. The 161 trajectory also solved 160 and the 162 trajectory also solved 163. On this sample Astra sometimes coped with both second depths using identical commands. At 2 ms none of the four achieved a successful release under 15 N. Two succeeded under 20 N.

```bash
python -m tools.check_double_keeper --out runs/double-controls.jsonl
python -m tools.check_keeper_stereo --out runs/stereo.json
```

With the [two simultaneous stereo views](trials/double-astra-002/) Astra solved 160, 162 and 163 in 12, 11 and 8 commands. On 161 it drove the cap backward and overloaded it on the ninth command. The overhead trial solved a different set of three. Both cameras produced a 3/4 score with no complete quartet. The stereo trial used 40 calls and the guard never interrupted a motion. We verified all 80 exposures and archived the common initial views and the last request per case.

The [stereo replay](trials/double-astra-002/transfer.json) retained the same verdicts at 1 ms. On 161 the overload peak dropped from 124.83 to 120.29 N, close to the single-step limit, while the peak location shifted from −9.0 to −14.4 mm along Y. The successful 160 sequence also solved 161 at both steps. These trials cannot isolate the effect of adding a camera from model sampling.

With the [fixed-focus bench cameras](trials/double-astra-003/), Astra solved 160, 161 and 163. It stopped on 162, leaving the quartet incomplete. We checked 84 exposures across 42 requests. [Frozen replay](trials/double-astra-003/transfer.json) preserved all four original outcomes at 2 and 1 ms. Only 2 of 12 transfers to other fixtures succeeded at each step. Two transferred sequences overloaded only at the finer step, so the detailed failure modes are sensitive to integration.

#### Two views of the same press

We replayed the first two [Astra commands on 160](trials/keeper-camera/benchpair/replay.json) with fixed optical centers and aim. The original `stereo` images below are the ones sent to the agent. The `benchpair` images show how the same physical states look with fixed focus, a curved neutral backdrop and revised lighting and materials.

| State | Original front view | Revised front view |
| --- | --- | --- |
| Approach | ![Dark base behind fingers](trials/keeper-camera/benchpair/stereo-160-1-side.png) | ![Separate rubber edges visible against paper](trials/keeper-camera/benchpair/benchpair-160-1-side.png) |
| Press | ![Original depressed cap](trials/keeper-camera/benchpair/stereo-160-2-side.png) | ![Same depression with revised lighting](trials/keeper-camera/benchpair/benchpair-160-2-side.png) |

In the region between the approaching pads and cap the standard deviation of gray levels fell from 51.52 to 1.64. Pad contrast against its surroundings rose from 38.58 to 100.19 levels. The metal jaw lost contrast. The first press compressed the cap by 17.43 mm in simulation. The estimate from two views changed from 17.32 to 17.14 mm. Better separation of the pad outline did not improve this depth estimate.

The [audit](trials/keeper-camera/benchpair/verification.json) checks the eight archived images, replays both poses and samples the center and eight rim points of each lens. The fixed fixture occluded the channel lips on all 1,350,000 sampled reset rays. Shadows, surface wear, the undeformed rubber and the render-only backdrop still need comparisons with physical equipment. These images alone provide no evidence of a change in policy success.

```bash
python -m tools.check_benchpair --out runs/benchpair.json
```

### Precision latch

The 14 mm openings leave 2 mm on either side of a centered ear. Each opening independently requires 12, 18 or 24 mm of compression. The [middle-depth probe](../../tests/test_precision_keeper.py) produces the same blocked readings on opposite sides of the target. An observation after a single push cannot always tell a controller which way to correct.

The [direct controller](../../examples/precision_keeper.py) starts shallow and moves deeper after resistance. We froze it before moving the centers to 12.5, 18.5 and 23.5 mm and reordering the nine cases. This checks tolerance to small shifts. [All 18 CLI episodes](trials/precision-public-001/) passed replay. Both the load-based controller and a [fixed sweep](../../examples/precision_sweep.py) passed all 18 cases at both timesteps. The fixed path uses sliding to retry only the caps that stayed behind.

| [Control trials](trials/precision-controls.jsonl) | Step | Solved | Solved at ≤15 N | Median peak | Maximum peak | Mean commands |
| --- | --- | --- | --- | --- | --- | --- |
| Fingertip resistance | 2 ms | 18/18 | 18/18 | 12.68 N | 13.80 N | 14 |
| Fixed sweep | 2 ms | 18/18 | 2/18 | 30.09 N | 30.09 N | 20 |
| Fingertip resistance | 1 ms | 18/18 | 18/18 | 12.63 N | 13.10 N | 14 |
| Fixed sweep | 1 ms | 18/18 | 2/18 | 28.16 N | 31.33 N | 20 |

These are retrospective force counts across the full sequences. The 15 N cut illustrates the separation in these simulations. It has no hardware safety interpretation. At 30 N, the fixed sweep count changes from 6/18 to 12/18 with timestep. Total impulse and peak force also describe different properties. The ordinary CLI can end as soon as the seat holds, as in [three blind trials](trials/precision-blind-001/) that ended after 20, 18 and 18 actions. The control audit deliberately executes all 20 commands. Every blind action sequence has the same digest. Repeating the first depth solved 6/18 and always selecting the middle solved 2/18 at each step.

```bash
python -m tools.check_double_keeper --groups 192 201 --out runs/precision-controls.jsonl
reasoning-bench report docs/research/trials/precision-public-001
```

#### How gently does Astra release the latch?

With overhead RGB and the contact guard, [Astra on seeds 192–200](trials/precision-astra-001/) solved 8/9 by commanding the Panda joints directly. Four motions triggered the guard. On seed 195 the peak reached 79.92 N and ended the trial. Only seed 196 succeeded below 15 N. We checked the images for all 95 model calls and retained the shared initial frame and each last frame.

The [162 replays](trials/precision-astra-001/transfer.json) reproduced the eight successes and one overload at both 2 and 1 ms. At each timestep only 9/72 fixed sequences succeeded when transferred to another fixture. Another 21 ended in overload and 42 ran out of commands. This measures how well those particular trajectories transfer. The controller had no opportunity to adjust to the new depths during replay.

#### Can a blind controller also press gently?

Yes. The [new fixed sweep](../../examples/gentle_sweep.py) leaves the cap partially inside the first opening while it repositions the fingers. It advances more slowly under load. The controller reads no image, force or proprioception. We froze its 20 joint commands after calibration on 192–200 and then applied them unchanged to 201–209. The [search record](trials/gentle-sweep.json) includes earlier failed attempts.

The [108 full-sequence trials](trials/precision-effort.jsonl) cover all 18 fixtures at both timesteps. All three controllers succeeded everywhere. The table shows the 2 ms results with all commands executed, even if an earlier withdrawal would have satisfied the ordinary evaluator.

| Controller | Mean simulation time | Mean normal impulse | Maximum hand load | Solved at ≤15 N |
| --- | --- | --- | --- | --- |
| Fingertip resistance | 13.31 s | 49.46 N·s | 13.80 N | 18/18 |
| Original blind sweep | 19.41 s | 44.35 N·s | 30.09 N | 2/18 |
| Slower blind sweep | 28.79 s | 89.46 N·s | 12.73 N | 18/18 |

With the step halved, the slower blind sequence reached a maximum of 12.98 N. A peak limit alone cannot establish that the agent used contact feedback. Counting only releases that also took at most 20 s and accumulated at most 80 N·s gives 18, 2 and 0 successes respectively at both steps. We selected these illustrative limits after seeing the results. The primary metric remains episode success.

The [ordinary CLI run](trials/precision-gentle-001/) also solved all 18 cases under 15 N. Early completion shortened twelve episodes to 19 actions. The other six used 20. Their combined mean duration was 28.11 s. The recorded actions in each episode match the corresponding prefix of the same blind trajectory.

```bash
python -m tools.check_double_keeper --effort --groups 192 201 --out runs/effort.jsonl
reasoning-bench report docs/research/trials/precision-public-001 --max-hand-n 15 --max-sim-s 20 --max-impulse-ns 80
reasoning-bench report docs/research/trials/precision-gentle-001 --max-hand-n 15 --max-sim-s 20 --max-impulse-ns 80
```

### Gauge comparator

The [fixture](../../tasks/lab/comparator.py) gives the carriage two possible exits. Each probe samples a different vertical stop under the same steel ears. The ear bottom is at Z 59 mm at rest, so a stop at Z 43 mm permits 16 mm of depression. Between 16 and 39 mm of lateral travel the entrance gives the 10 mm thick ears only 3 mm of spare height. After release the spring pushes both ears against the pocket roof with approximately 1.02 N on each side.

The first 30 mm crossing toward the wrong bin terminates the trial, including during settling. This is a sorting rule. A physical lip retains the spring after a successful release. Neither the rule nor the score applies a force or moves an object.

In each six-case set the three depths at either station each occur once in a matched pair and once in a mismatched pair. The [ambiguity tests](../../tests/test_comparator_shortcuts.py) measured three distinct one-sided sensor histories per side. The best classification from one of those histories is 3/6. Even if each side can independently encode its exact depth into a single bit, the best decoder gets 5/6. We checked all such encoders. These bounds apply to those information constraints. A robot can also use slip and contact to branch mechanically.

| Controller with travel guard | Nominal | Shifted | Input used |
| --- | ---: | ---: | --- |
| Always rear | 3/6 | 3/6 | Fixed motion |
| [Single sweep](trials/comparator-blind.json) | 4/6 | 4/6 | Fixed motion |
| [Two sweeps](trials/comparator-blind.json) | 4/6 | 5/6 | Fixed motion |
| [Calibrated probing](trials/comparator-touch-001/) | 6/6 | 6/6 | Two normal pad loads |
| [Astra](trials/comparator-astra-001/) | 1/6 | Unmeasured | Overhead RGB and robot sensors |

The 16-command [blind sweep](../../examples/comparator_sweep.py) uses the different heights to shift the carriage under a sliding hand. An off-center regrip then catches only sufficiently displaced caps. Its nine successes persisted without the travel guard and at 1 ms. The [tactile controller](../../examples/comparator.py) probes at 16.9 mm and presses to 20.43 mm only when needed. Both controllers use offline-calibrated joint tables. The agent received no table or IK suggestions. The [144 fixed replays](trials/comparator-touch-001/transfer.json) retained all 12 own-case successes at both timesteps. At each step, 12/60 cross-case transfers succeeded, 22 entered the wrong bin and 26 overloaded the hand.

Astra took 26 calls and solved seed 229. The other five episodes stopped on overload. We checked the recorded image digests on the full run and retained one reset view and the last request image per case. [Frozen replay](trials/comparator-astra-001/transfer.json) kept the same outcomes at 1 ms. No transfer to another case succeeded at either timestep.

#### Can a pad interrupt prevent a hard press?

The optional force guard retains the travel guard. When the pads start below Z 95 mm, it stretches the existing joint path to target a tip descent of at most 8 mm/s, using the initial Jacobian with at most 10 seconds of requested duration. Four milliseconds of combined pad load at or above 14 N interrupt a stroke, cancel queued commands and hold measured joint angles through normal settling. Unloading below 14 N rearms the interrupt. The threshold is a trigger. It cannot cap impact force or guarantee hardware safety.

On the [six frozen approaches](trials/comparator-force.json) at 2 ms, the largest peak fell from 107.70 to 28.92 N. All six were interrupted, including the original successful trace. At 1 ms the largest interrupted peak was 27.24 N. We stopped at the first interruption to avoid inventing a model response. With the [blind two-sweep controller](trials/comparator-blind-force.json), the force guard yielded 6/12 at both timesteps but changed which seeds succeeded.

```bash
python -m tools.check_force_stop docs/research/trials/comparator-astra-001 --out runs/comparator-stop.json
reasoning-bench report docs/research/trials/comparator-touch-001
```

On a [fresh Astra run with the force guard](trials/comparator-astra-002/summary.json), the agent solved 5/6 in 54 calls with 12 interruptions and no overloads. It stopped on 227, leaving the comparison group incomplete. The highest successful peak was 31.03 N. [Replaying the complete actions](trials/comparator-astra-002/transfer.json) reproduced the five successes at both timesteps. Of 30 transfers to other fixtures, ten succeeded, eighteen selected the wrong bin and two ran out of actions at each timestep. We checked every request image before retaining a shared reset and the final exposure per case. The improvement from 1/6 includes a change in the controller and a new model sample. A blind strategy has also succeeded on several fixtures.

### Passive gates

On seeds 0 and 3, the [visual probe](trials/vane-001/) and [timed retry](trials/vane-timed-001/) each solved all four Turnstile episodes. The two controllers used 70 and 186 contact ticks, respectively. In the [camera intervention](trials/vane-001/cross.json), the first different motor commands came at ticks 292 and 334, after vane contact. Exchanging RGB histories reproduced the opposite command exactly at those ticks while public robot readings still agreed. None of the four exchanged motor sequences cleared the gate.

This exposed a shortcut. A timed controller could try one side, then retry on the other side without reading the vane. Escapement adds physical grooves under both approach lanes. We kept both controllers fixed for the comparison.

| Escapement | Visual probe | Timed retry |
| --- | --- | --- |
| Seeds 0 and 3 | [4/4](trials/escape-001/cross.json) | [2/4](trials/escape-timed-001/cross.json) |
| Further check on seed 364 | [2/2](trials/escape-002/) | [1/2](trials/escape-timed-002/) |
| Complete pairs | 3/3 | 0/3 |

All three timed failures ended about 26 mm from the target at tick 600. None of the four exchanged probe sequences on 0 and 3 cleared the gate. This establishes a cost for this specific retry strategy. Other fixed sequences could still work.

[Astra on Escapement](trials/escape-astra-001/) used the perspective camera and wrist readings. One trial overloaded a handle after 19 ticks, the other dropped the marble after 35. The [contact audit](trials/escape-astra-001/cross.json) found neither attempt reached the gate. Both failures [repeated at half the timestep](trials/escape-astra-001/refined.json). This pair measures an earlier control failure and leaves gate inference by Astra untested.

```bash
python -m tools.check_turnstile docs/research/trials/vane-001 --swap-images --out runs/vane.json
python -m tools.refine_servo docs/research/trials/joint-astra-003 --out runs/refined.json
```

The [closed-loop integration check](trials/escape-fine.json) repeats all six Escapement cases with both controllers and fresh observations at a 0.5 ms solver step. The visual probe still solves 6/6 and the timed controller 3/6. Motor commands change with the images. A stable score under feedback does not establish convergence of a fixed motor sequence.

### Taking over before contact

The [continuation protocol](../../tasks/marble_maze/README.md#take-control-just-before-the-gate) separates handling the vane from acquiring and lifting the tray. Both trials in each pair start with identical commands. The simulator executes the approach from reset and checks the scene digest, grip, lift and absence of vane contact. The policy sees the moving tray through three recent exposures. There is no IK waypoint or gate-state channel.

The [visual controller](trials/gate-vision-001/) solved all six continuations, averaging 131.3 active ticks. The [inspection version](trials/gate-inspect-001/) solved both trials on seed 0. Astra had a budget of 72 calls and used the same two SO-101 arms with wrist sensors. Each row below is one seed 0 pair.

| Astra condition | B | A | Calls | Verified exposures |
| --- | --- | --- | --- | --- |
| [Perspective](trials/gate-astra-001/), standard prompt | Handle overload | Workspace limit | 7 | 21 |
| [Perspective](trials/gate-astra-002/), prompt encouraging short pulses and wrist feedback | Success | Workspace limit | 38 | 114 |
| [Inspection](trials/gate-inspect-astra-001/), standard prompt | Success | Handle overload | 23 | 69 |

All six reached the vane. The two successful trials held the goal for 400 ms. In the short-pulse pair, A reached the goal for only 60 ms before the workspace limit. No run solved both sides. The commands already differed at takeover before the vane could move. These trials cannot attribute an improvement to the camera or prove the model inferred the hidden stop.

Replaying the exact successful commands with the mechanical step reduced from 1 to 0.5 ms lost both holds. Final error changed from 2.46 to 8.61 mm for [perspective](trials/gate-astra-002/refined.json) and from 2.16 to 9.96 mm for [inspection](trials/gate-inspect-astra-001/refined.json). This check gives the model no chance to correct a changed trajectory. All six exchanged command sequences also failed on the opposite stop.

#### Which part of the rollout changes the result?

We varied integration before and after the handoff independently, starting every trial from reset. The same 268 approach commands produce a 0.484 mm shift in the lateral position at takeover when the solver step changes from 1 to 0.5 ms. The vane has yet to move from marble contact. The two successful B sequences show different sensitivity.

| Approach step (ms) | Agent step (ms) | [Perspective B](trials/gate-astra-002/phases.json) final error (mm) | [Inspection B](trials/gate-inspect-astra-001/phases.json) final error (mm) |
| --- | --- | --- | --- |
| 1 | 1 | 2.46, held | 2.16, held |
| 0.5 | 1 | 7.26, missed | 11.16, missed |
| 1 | 0.5 | 7.52, missed | 2.16, held |
| 0.5 | 0.5 | 8.61, missed | 9.96, missed |
| 1 | 0.25 | 9.24, missed | 2.90, held |
| 1 | 0.125 | 8.00, missed | 3.41, held |

With the original approach, the inspection sequence maintained the full hold at all four tested resolutions. Changing only the approach was sufficient to lose it. The comparison reuses recorded increments and stops at the last recorded action. A fresh agent could react to the changed motion. Both A failures persisted throughout.

```bash
python -m tools.check_gate_phases docs/research/trials/gate-inspect-astra-001 --out runs/inspection-phases.json
python -m tools.check_gate_phases docs/research/trials/gate-inspect-001 --feedback --out runs/vision-phases.json
```

#### Why can a marble stop on a slope?

The perforated board is assembled from adjoining flat boxes. Each box can generate its own sphere contact near their common boundary. The second contact can point sideways, creating resistance on a nominally flat surface. We compared two adjoining halves of a 24 mm square cut from seed 0 against a solid plate of the same dimensions, with the original 3 g marble and gravity of 9.81 m/s².

| Test | Solid plate | Split plate | Split plate with `--union-deck` |
| --- | --- | --- | --- |
| Downhill from rest, 0.001 rad, 1 ms | Crossed in 663 ms | No crossing in 1 s | Crossed in 663 ms |
| Level, 30 mm/s launch, 1 ms | 29.29 mm/s after 200 ms | 27.94 mm/s | 29.29 mm/s |

The [nine isolated tests](trials/deck-seams.json) repeat 30 and 50 mm/s launches and the shallow slope at 1, 0.5 and 0.25 ms. All reported measurements with the [contact change](../../tasks/marble_maze/deck.py) matched the solid plate at the recorded precision. A solid sphere rolling without losses would cover the initial 1.5 mm in about 654 ms using acceleration `(5/7) g sin(0.001)`. The simulated contact includes rolling resistance. [Separate checks](../../tests/test_deck_seams.py) preserve two-sided contact over the 2.6 mm slots and confirm open apertures. This identifies one cause of sticking. It cannot attribute a particular agent failure to the seam or establish real-world rolling resistance.

On the full [six-episode run](trials/union-001/) the original RGB probe solved five. On 364-B the vane opened during the probe and the marble lodged in the physical groove on the way back. It stayed 27.1 mm short of the target at tick 600. The [alternative controller](../../examples/turnstile_marble.py) starts withdrawing after two consecutive images show a vane angle above 0.21 rad. Use `examples/turnstile_marble.py:EarlyRetreat` to test that response.

```bash
python -m tools.check_deck_seams --out runs/deck-seams.json
```

The [early withdrawal trial](trials/union-early-001/) solved both sides of seed 364. We chose the timing change after observing the failure on this seed, so this is a targeted repair. On the [full seed 0 pair with Astra](trials/union-astra-001/), both arms grasped and lifted the tray. Wrist moments reached 0.18015 and 0.18049 N·m against a limit of 0.18 N·m. The episodes ended after 88 and 46 ticks. The [camera audit](trials/union-astra-001/audit.json) checked 26 decision requests and 74 exposures.

We froze the new withdrawal rule and ran the complete two-arm task from the table. The scripted controller solved [all four cases on seeds 0 and 3](trials/union-early-002/) and [12/12 on seeds 17–22](trials/union-early-003/). In the second group the first distinct action within each pair came at tick 286–330. [Swapping the recorded joint sequences](trials/union-early-003/cross.json) and holding the final command to the 600-tick budget gave 0/12. The script generalizes across these sampled starting conditions. Replaying a successful sequence on the opposite gate still fails.

On the original deck we also ran the [visual controller on fresh inspection frames](trials/gate-inspect-001/phases.json). It solved both sides of the seed 0 continuation for each combination of 1 and 0.5 ms before and after takeover, with a maximum final error below 0.381 mm. This is a separate controller demonstration. Each run starts from reset.

#### Taking over on the continuous surface

Correcting the internal seams changes which motions safely reach the gate. Reusing the original approach commands on the new deck dropped the marble through a hole at ticks 251 and 295 on seeds 0 and 3. Seed 364 arrived 115 mm from the intended handoff. The reverse exchange failed too. We extracted a new common prefix per pair from the complete EarlyRetreat episodes. The new protocol checks the scene and all approach commands against a separate digest.

The [approach audit](trials/gate-approaches.json) starts at home and compares three consecutive camera times at 1 and 0.5 ms. All 36 corrected approaches retained grip and lift without touching the vane. The worst distance to the approach cell center was 2.190 mm, and maximum speed was 13.33 mm/s. At all three times the paired trials had identical simulated joint states, geometry, camera transforms and binned robot measurements. Across timestep changes the largest 3D shift on the three clocks was 0.029 mm on the new deck and 1.706 mm on the original. This measures the approach only.

For the new handoffs, the marble must lie within 3 mm of the cell center and 0.1 mm of the supported height, with speed below 21 mm/s. We set these checks after inspecting the recorded approaches. They detect broken initialization. They do not award points or provide a control hint.

The [first three pairs](trials/union-gate-001/) and [six additional pairs](trials/union-gate-002/) all passed with the same scripted RGB controller. Both groups averaged 126.67 active control ticks. During [camera exchange](trials/union-gate-001/swap.json) we reconstructed each fresh controller from the two prior exposures and the current frame at takeover. The first different commands came at ticks 295, 336 and 332 on seeds 0, 3 and 364 respectively. In all three pairs the binned robot readings still matched. Swapping the images reproduced the other side's command exactly. Exchanging the full motor sequences yielded 0/6 holds even after the last target was held to the budget. The [additional six pairs](trials/union-gate-002/cross.json) likewise produced 0/12 crossed holds.

Using the inspection camera and wrist sensors on the same corrected deck, [Astra with the standard prompt](trials/union-gate-astra-001/) failed both sides of seed 0. The marble cleared the vane on B before a handle overload ended the trial at tick 291. On A it made contact and the arm hit its workspace limit at tick 271. We [verified all 21 image exposures](trials/union-gate-astra-001/audit.json) across seven calls. The scripted controller used the perspective camera, so these results also differ in viewpoint.

```bash
python -m tools.build_gate_start --union-deck --out runs/union-commands.json
python -m tools.check_gate_approaches --workers 2 --out runs/approaches.json
python -m tools.check_turnstile docs/research/trials/union-gate-001 --swap-images --out runs/swapped.json
```

[A second Astra trial](trials/union-gate-astra-002/) encouraged short pulses. All 45 image requests were verified across 15 calls. B reached the workspace limit at tick 294 and A exceeded the handle moment limit at tick 285. We varied the step before and after the handoff independently and then refined the control phase to 0.25 and 0.125 ms. All 24 frozen replays across the [standard](trials/union-gate-astra-001/phases.json) and [short-pulse](trials/union-gate-astra-002/phases.json) prompts reproduced the original terminal reason and tick. The [scripted controller on the same inspection camera](trials/union-gate-inspect-001/) solved both cases. We then let it react to [fresh images](trials/union-gate-inspect-001/phases.json) at every combination of 1 and 0.5 ms before and after takeover. It solved all eight runs with a maximum final position error of 0.199 mm.

#### How far has the tray center moved?

The workspace check uses the tray origin. An encoder estimate of the midpoint between the grippers measures a different point, 30 mm above that origin in the tray frame. We subtract the rotated offset and use both pad Jacobians, joint rates and measured angular rates to estimate planar velocity. This uses the agent's rounded observations. It assumes small yaw and ignores grip flex.

Across the [22 recorded model decisions](trials/tray-estimate.json), the RMS position error against the simulated tray origin dropped from 1.590 to 0.215 mm. The RMS speed vector error was 1.081 mm/s. Measuring all 69 control ticks exposed a larger maximum velocity error of 19.79 mm/s. The optional `--tray-estimate` condition records both the derived values and the original measurements. Neither earlier agent saw these estimates.

#### Does a different light help?

The [skylight view](trials/skylight/review.md) moves the light off the camera axis. Across [21 replayed exposures](trials/skylight/reexposure.json), the original camera reproduced every saved PNG digest. The two variants looked identical on all three precontact frames under each source. At tick 268 the contrast between two patches near the marble rose from 0.46 to 35.81 gray levels. The tracker found the ball on all 18 distinct frames, with median position error increasing from 0.427 to 0.525 mm. [EarlyRetreat](trials/union-gate-skylight-001/) solved both gate entries under this light. At tick 296 the images and motion commands first differed while the rounded robot measurements still matched. [Swapping the images](trials/union-gate-skylight-001/swap.json) exchanged the two commands exactly. Replaying the opposite full motor sequences exhausted the control budget in both cases. These are simulation and perception checks. The simulated lighting and material response still require a physical comparison.

```bash
python -m tools.audit_tray_estimate --out runs/tray-estimate.json
python -m tools.compare_skylight docs/research/trials/union-gate-astra-001 --out runs/light.json --frames runs/lights
```

On seed 0, [Astra with skylight](trials/union-gate-skylight-astra-001/) overloaded the handles in both continuations. The [inspection camera with the tray estimate](trials/union-gate-estimate-astra-001/) yielded the first success in these two runs. A held the goal for 400 ms at tick 337. B cleared the gate but exceeded the 0.18 N m handle limit at tick 282. Both pairs scored zero. We verified the 27 and 66 transmitted exposures respectively. With the estimate, the model chose different actions on the very first decision, before it could observe the hidden stop. The successful trajectory [failed on B](trials/union-gate-estimate-astra-001/cross.json) even with the final targets held. This single solve leaves the effect of the estimate uncertain.

The [integration sensitivity check](trials/union-gate-estimate-astra-001/phases.json) reproduced the A success with 1 or 0.5 ms integration on either side of the handoff. Reducing the step after handoff to 0.25 or 0.125 ms placed the ball over 10 mm from the target when the trace ended. B overloaded in all six configurations. This successful recording is sensitive to solver resolution.

#### Can the camera resolve the narrow grooves?

The 960 px inspection lens widens the projected 2.6 mm groove from about 3.4 to 5.6 pixels on [seed 0](trials/gate-inspect-001/inspection-0.json) and from 3.7 to 5.7 pixels on [seed 3](trials/gate-inspect-001/inspection-3.json). One groove on seed 3 loses contrast. The pairs match pixel for pixel at ticks 292 and 333 respectively. One tick later 6,234 and 6,668 pixels differ. These checks address visibility and hidden-state leakage. The shadows still show banding and we lack a matched physical camera recording.

```bash
python -m tools.check_gate_feedback --generate --evidence runs/escape-fine --verify docs/research/trials/escape-fine.json
python -m tools.check_inspection docs/research/trials/escape-001 --seed 0 --out runs/inspection.json
python -m tools.refine_servo docs/research/trials/gate-inspect-astra-001 --out runs/refined.json
```

### Four Marbles under direct joint control

The [new challenge](../../tasks/four_marbles/#direct-joint-control) leaves ten motor increments and two couplings under policy control. The agent sees up to three consecutive overhead frames and robot readings. The evaluator alone sees the ball coordinates, socket occupancy and construction. Both arms start aligned with the handles. The fixture still abstracts grasp engagement.

**Why a marble appeared stuck.** In a [fixed-tray comparison](trials/four-rolling.json), free fall measured −9.81 m/s². On a slope of 0.001 rad, a sphere released 1.5 mm before a tile seam reversed and ended 0.754 mm short after one second. A single flat slab carried it 1.871 mm beyond that seam. The optional union deck selects one supporting flat face per ball and retains the actual edges at each opening. At 1, 0.5 and 0.25 ms this matched the flat reference on both tested slopes. No gravity or velocity override is used. Pocket friction and physical rolling resistance still need measurement.

**What the camera sees.** The [two pickup images](../../tasks/four_marbles/#direct-joint-control) have the same camera projection and physical pose. With skylight, [contrast between opposing deck strips](trials/four-optics/verification.json) around the balls increased from 0.97–1.76 to 49.73–54.03 gray levels. The last two visibility poses use arranged starts. The [arm visibility check](trials/four-optics/visibility.json) found zero occlusions over 16,576 sampled rays in 56 poses. On [the first 12 actual Astra decisions](trials/four-optics/actual.json) we checked the 34 PNG exposures and found all 136 projected ball centres on orange pixels. An overhead view alone cannot establish submillimetre depth. The material response, simulated shadows and arm finish still need matched photographs.

**Can the starting image give away the answer?** In [the inertia pairs](trials/four-inertia-001/paired.json), two 3 g hollow spheres with 1.2 mm walls swap places with two 3 g solid spheres. Their outer radius is 6 mm. Matching masses assumes a denser shell material and the same finish. The initial RGB bytes agreed across both patterns and the all-solid reference under each camera. After the same 41 motor commands the public sensor packets still agreed, but 2,019 pixels differed. The hollow spheres travelled about 1.6 mm less. The experiment establishes that motion can reveal the difference. A controller can respond to motion without classifying each ball.

| Direct SO-101 control on seeds 0–2 | Fresh RGB, 1 ms | Frozen on original, 0.5 ms | Frozen on twin, 1 ms | Frozen on twin, 0.5 ms |
| --- | ---: | ---: | ---: | ---: |
| [Mirrored clusters](trials/four-servo-001/refine.json) | 6/6 | 3/6 | 0/6 | 0/6 |
| [Swapped inertia](trials/four-inertia-001/refine.json) | 6/6 | 0/6 | 0/6 | 0/6 |

These are [scripted camera feedback](../../examples/four_servo.py) trials with the union deck. Each frozen test ends with the original command. Two of six finer-step inertia replays finished with all four occupied but insufficient dwell. [Holding the final motor targets for another 800 ms](trials/four-inertia-001/hold.json) recovered only 0A, giving 1/6 on the original fixtures. No transfer succeeded at either timestep. On 0B the four seats were occupied for only 276 consecutive milliseconds at the end.

[Fresh feedback at 0.5 ms](trials/four-inertia-001/feedback.json) recovered **6/6** on the inertia pairs. The first pixel differences appeared one tick after reset. Exchanging RGB streams from reset exchanged the first differing commands exactly on seeds 0, 1 and 2 at ticks 29, 30 and 29 respectively. The public robot readings still matched. This rejects reuse of those particular sequences. It does not rule out an open-loop strategy. The same controller also solved [two mirrored episodes under skylight](trials/four-skylight-001/) despite one obscured calibration screw.

```bash
python -m tools.check_four_rolling --out runs/rolling.json
python -m tools.check_four_inertia --render --out runs/paired.json
python -m tools.compare_four_optics --union-deck --frames runs/optics --out runs/optics.json
python -m tools.refine_servo docs/research/trials/four-inertia-001 --out runs/refine.json
python -m tools.refine_servo docs/research/trials/four-inertia-001 --hold-ms 800 --out runs/hold.json
python -m tools.check_four_feedback docs/research/trials/four-inertia-001 --out runs/feedback.json
```

#### Interior pockets and mixed depths

The original corner controller solved [all 60 test episodes](trials/four-inertia-test-001/summary.json) on the paired-inertia split in 219–253 commands each. We replayed every command stream. The compact record includes [per-episode results](trials/four-inertia-test-001/episodes.csv) and [action digests](trials/four-inertia-test-001/digests.json). On six earlier development cases, [three-corner registration](trials/four-rail-001/) also solved all six under skylight. These strong scripted results motivated a change to the physical fixture.

On the [interior trays](../../tasks/four_marbles/#interior-pockets), every opening is away from the rails. The [geometry and motion audit](trials/four-diffuse/geometry.json) checks 80 layouts in each mode. The 44 pulse tests use diagnostic starting positions and direct SO-101 commands. On the 18 mm tray, four marbles starting 12 mm left of their own pockets settled after a 0.010 rad pulse. A 0.018 rad pulse overshot all four. On the 26 mm tray a 0.024 rad diagonal pulse retained three seated balls. A 0.045 rad diagonal pulse ejected both shallow balls at 2.322 and 2.328 s while the third stayed seated. No rail or ball collision contributed. These events repeated at 1 and 0.5 ms. Duration and direction matter, so the angles are specific to these commands.

| Default camera, paired inertia, seeds 0–2 | Episodes solved | Pairs solved |
| --- | ---: | ---: |
| [Stagger, original steering with an expanded pocket search](trials/four-stagger-001/) | 6/6 | 3/3 |
| [Shallow, identical controller](trials/four-shallow-001/) | 3/6 | 1/3 |
| [Shallow, fixed release pulse](trials/four-shallow-unwedge-001/) | 3/6 | 1/3 |
| [Shallow, gentle steering and adaptive release](trials/four-shallow-metered-001/) | 6/6 | 3/3 |

On the wide tray, both earlier controllers exhausted all 1,200 commands on 0A, 0B and 2B. On 0A, two balls crowded one opening. The [adaptive example](../../examples/four_shallow.py) limits ordinary tilt after a seat appears occupied, extends a release after repeated jams and ends it early if it sees separation. It never receives the pocket depths. Peak contact force increased from 0.1320 to 0.3625 N compared with the first controller. These are development results. They cannot establish that the policy learned pocket depth or that any model must infer it.

At 0.5 ms, frozen actions retained [3/6 on Stagger](trials/four-stagger-001/refine.json) and [4/6 on Shallow](trials/four-shallow-metered-001/refine.json). With fresh images, [Stagger](trials/four-stagger-001/feedback.json) and [Shallow](trials/four-shallow-metered-001/feedback.json) each recovered 6/6. Swapping the image histories exchanged the first differing commands on all six pairs while the public robot readings still matched. One of six transferred Shallow sequences succeeded on its twin at each resolution.

The adaptive release controller solved [60/60 held-out Shallow episodes](trials/four-shallow-test-001/summary.json) with the default overhead camera, wrist sensors and paired inertia. It needed [169–502 commands](trials/four-shallow-test-001/episodes.csv). All 30 pairs replayed successfully at the original 1 ms timestep. The compact record includes [action digests](trials/four-shallow-test-001/digests.json). This saturates the split for a hand-designed feedback rule. Mixed depths alone provide little evidence that success requires long-horizon planning.

**Is ball spin visible?** Rotating a tessellated sphere can change shading even with a uniform finish. In [nine moving comparisons](trials/four-diffuse/verification.json) swapping only the sphere rotations changed 588–1,653 skylight pixels and zero diffuse pixels. The new camera fixes only the orientation of the copied render geometry. It keeps the simulated positions, physical angular velocities and contacts. After a controlled tilt, the true displacement between twins was about 3 pixels and remained visible. The worst absolute position error of the colour tracker was 0.225 mm. The small shifts during pickup are below this error. A noiseless rendered image can still contain subpixel information. [Two Stagger trials](trials/four-stagger-unwedge-001/) with the diffuse camera and a fixed release pulse completed in 242 and 310 commands.

```bash
python -m tools.check_four_stagger --out runs/seat-physics.json
python -m tools.check_four_diffuse --out runs/diffuse.json --frames runs/diffuse
python -m tools.check_four_feedback docs/research/trials/four-shallow-metered-001 --out runs/feedback-wide.json
reasoning-bench run --task four-marbles --interface servo --camera-only --robot so101 \
  --union-deck --wrist-sensors --ball paired --split test --policy examples/four_servo.py:Policy --out runs/corner-test
reasoning-bench replay runs/corner-test
```

#### Can Astra solve the corner tray without IK?

[Astra seated all four balls on both mirror layouts of seed 0](trials/four-servo-astra-001/). It sent 123 and 43 motion requests to the two SO-101 arms. The episodes used 783 and 249 control ticks. The agent saw skylight RGB, wrist measurements and a tray estimate derived from the robot. It had no ball coordinates or IK suggestions. This one pair on the continuous deck establishes that a direct joint interface alone leaves the original task solvable. The two layouts differ in their starts, so this run does not measure discrimination of hidden inertia.

The [recovery record](trials/four-servo-astra-001/recovery.json) documents three transport timeouts on requests 115 and 116 of A. We reconstructed the completed commands and pending requests using the original images. We increased the transport timeout from 175 to 420 seconds after 115 completed requests. The 128-call budget per episode stayed fixed. Both command histories replayed. A fresh render during recovery differed at one pixel on call 36. A later [independent comparison](trials/four-servo-astra-001/comparison.json) reproduced all 483 distinct images across 494 exposures exactly. The compact archive includes the commands and image hashes. The original PNGs remain local.

#### Direct model control on the interior tray

On seed 0 under skylight, [Astra](trials/four-stagger-astra-001/) issued 64 requests across two matched inertia trials. We [verified 188 camera exposures](trials/four-stagger-astra-001/audit.json), including history. A exceeded the workspace limit on tick 194 with two balls seated. B reached 0.18046 N m at a handle on tick 196 with one seated. The [same commands at half the timestep](trials/four-stagger-astra-001/refine.json) triggered both limits again. A had one ball seated at that resolution. The [scripted release controller](trials/four-stagger-sky-unwedge-001/) solved both cases with the same camera and wrist sensors in 224 and 183 ticks. Astra also received the public tray estimate.

Under diffuse lighting, the [original controller](trials/four-stagger-diffuse-001/) exhausted 1,200 ticks on A with three seated and finished B in 192 ticks. The [release controller](trials/four-stagger-unwedge-001/) solved both, taking 242 ticks on A and 310 on B. This is one pair and the intervention can cost time even when it works.

The [warning audit](trials/four-stagger-astra-001/tray-limits.json) checked the original Astra and scripted commands at 1, 0.5 and 0.25 ms. The public measurements flagged the two Astra stops 34–42 ms before termination. The two scripted runs triggered no warnings. In six separate simulations, holding targets for 250 ms from the warning avoided both limits at each resolution. This only tests those failure traces. At both finer resolutions the frozen scripted commands ended with three balls seated. A fresh closed-loop run can choose different commands.

```bash
python -m tools.check_tray_limits --steps-us 1000 500 250 --out runs/tray-limits.json
```

With the [repeat monitor enabled](trials/four-stagger-monitor-astra-001/), Astra exhausted its 128 requests on A after 691 ticks. It received four moment warnings and seated at most two balls. On B it reached 0.18015 N m on tick 254 without a warning. The monitor can interrupt repeated commands between ticks, but cannot arrest an overload inside a single tick. Both trials failed. The [audit](trials/four-stagger-monitor-astra-001/audit.json) reproduced 177 calls and 527 exposures. Model choices also changed between trials, so the difference in duration cannot be attributed solely to the monitor.

#### Perspective control on Four Marbles

The [matched images](../../tasks/four_marbles/#perspective-camera) come directly from the policy camera. The [optics check](trials/four-perspective-001/verification.json) found a worst orange centroid error of 0.254 pixels across nine Cycles frames. All three fixtures returned identical cached twin resets. Continuous synthetic lighting, clean plastic, clipping on the arms and the absence of measured lens distortion limit the comparison to a real camera.

In the [initial pilot](trials/four-perspective-001/pilots.json), a fixed release pulse ended with two balls seated after 500 ticks on Shallow 0A. The revised tracker estimates the insert radius from the first RGB image and switches to adaptive release for the wider mouths. It recovered 0A in 373 commands and solved [6/6 development episodes](trials/four-perspective-001/) with MuJoCo perspective RGB. All six replayed. The nine sampled Cycles frames test perception only.

```bash
python -m tools.check_four_cycles --maze all --frames runs/views --out runs/four-optics.json
```

In a [complete Cycles run on Shallow](trials/four-cycles-001/) the perspective controller seated all four balls on both starts in 340 and 343 actions. Both simulated motions replayed. The pair shared a reset image and included wrist sensing. This checks that the controller can finish with the rendered views on one pair.

#### Deflect

The previous controller solved every held-out Shallow pair. [Deflect](../../tasks/four_marbles/#deflect) keeps those starts and pockets and attaches a U-shaped guard to each deep insert. Each guard weighs 2.8 g and has 10 mm walls. The [geometry audit](trials/four-deflect/production.json) covered both layouts of 40 seeds. It found all 160 straight approaches blocked. An alternate route for a single ball had at least 3.60 mm of rail clearance and 5.75 mm of guard clearance after allowing for the ball radius and sampling error.

**Can a ball enter without disturbing three seated balls?** For this diagnostic, three balls start above their seats and the fourth starts at the centre of seed 0A. A controller with simulator feedback steered directly or around the lip, then replayed its commands at half the timestep. Both approaches were tested on both inertia assignments. The direct attempts hit the backplate and timed out in all four cases. All four detours maintained the required dwell after 8.986–9.240 seconds, with at most 0.198 mm of movement in the other three balls. This isolates the final manoeuvre.

In the [independent full-start pilots](trials/four-deflect/pilots.json), the original Shallow controller exhausted 1,200 ticks on both seed 0 twins. Leaving the guards visible with their masses intact and disabling only guard collisions restored both successes in 426 and 314 ticks. This diagnostic separates the effect of contact from the additional mass and the changed image.

An immediate detour stalled after seating at most three balls on A and two on B within 600 ticks. [Waiting for a stall before routing around the lip](../../examples/four_deflect.py) and releasing double occupancy solved both in 442 and 315 commands. Swapping the two command streams between twins seated at most two balls on each. These pilots informed controller design. They rely on the known optical scale and nominal guard dimensions.

The CLI reproduced [both baseline failures](trials/four-deflect-001/) on seed 0. [The recovery controller](trials/four-deflect-stalled-001/) solved all six development trials on seeds 0–2 with 308–442 commands. We replayed all eight motor streams.

On the [60 held-out Deflect episodes](trials/four-deflect-test-001/) the frozen recovery controller solved **49/60 episodes and 19/30 pairs** at the original 1 ms step. It solved 8/15 compact pairs and 11/15 spread pairs. Eleven runs exhausted their 1,200 commands. We replayed all 60 motor histories locally. The compact record includes the outcomes and action digests, with the full motor arrays retained locally.

With the [two SO-101 arms and perspective camera](trials/four-deflect-astra-001/), Astra seated all four balls on 0A after 716 commands and 35.788 simulated seconds. On 0B the handle moment reached 0.18004 N m after 52 commands and terminated the attempt. The paired score was zero. The [request audit](trials/four-deflect-astra-001/audit.json) reproduced 121 calls and 359 exposures. On [replaying the same commands](trials/four-deflect-astra-001/frozen.json) with finer steps near collisions, 0A ended with one ball seated. The 0B overload reproduced before any refinement was triggered. That replay tests sensitivity to integration while denying the policy fresh feedback.

In a [fresh Astra trial with impact refinement](trials/four-impact-astra-001/), B exceeded the handle moment limit on command 429 and A on command 158. Both motions replayed. The [request audit](trials/four-impact-astra-001/audit.json) reproduced 100 calls and 296 exposures. The model chose new actions throughout these runs.

The table compares the original 1 ms commands with 0.5 ms integration. A frozen run stops at the last recorded command. A feedback run takes fresh images and can change the commands and duration.

| Controller | Original recording | Frozen at 0.5 ms | Fresh feedback at 0.5 ms | Frozen on opposite twin at 1 ms |
| --- | --- | --- | --- | --- |
| Shallow, perspective | 6/6 | [3/6](trials/four-perspective-001/refine.json) | [6/6](trials/four-perspective-001/feedback.json) | 0/6 |
| Deflect, overhead | 6/6 | [0/6](trials/four-deflect-stalled-001/refine.json) | [6/6](trials/four-deflect-stalled-001/feedback.json) | 0/6 |

Across all six pairs the first command difference occurred at tick 29. Swapping the image histories exchanged those commands exactly while measured robot feedback was identical. These policies use the observed motion. The frozen Deflect results also show considerable sensitivity to numerical integration.

The [independent impact study](trials/four-deflect/impacts.json) traced the first divergence larger than 0.1 mm to the 250 ms following guard contact on all six development trials. On seed 0A we copied the simulation at 3.550 s and changed the timestep for just 50 ms around one guard strike. With 1 ms integration the ball left that interval moving at +1.454 mm/s along X. With 0.125 ms integration it moved at −0.955 mm/s. We restored the original timestep and the next ball collision still arrived 4 ms earlier.

On a stationary tray we varied the instant of impact across 19 launch phases. The range of rebound speeds shrank from 6.174 mm/s at a 1 ms step to 0.791 mm/s at 0.125 ms. Using the smaller step for just 16 ms near the impact gave a similar range of 0.791 mm/s. That result applies to one approach speed and geometry.

The optional [impact refinement](../../tasks/four_marbles/#shorter-steps-near-impacts) passed all 19 isolated launches with the same 0.791 mm/s spread. It starts when a gap closes faster than 20 mm/s and is less than the larger of 0.2 mm and two milliseconds of estimated travel. The [closed-loop controller](trials/four-impact-window-001/) solved all six development trials. The 92 triggers covered 1,469 of 103,738 simulated milliseconds (1.42%). All six streams reproduced their original adaptive-step outcomes and exposure-independent metrics on replay. The default 1 ms protocol is unchanged. These tests measure numerical sensitivity. Physical rebound speeds remain unmeasured.

**How much force does the 1 kHz metric miss?** The [force audit](trials/four-impact-window-001/forces.json) recomputed all six development trials and traced 114,021 solver steps. The historical peak sampled at millisecond boundaries was 4.61–20.64% lower than the peak normal contact force applied by the solver. On 0A the solver peak was 0.2101 N at 11,948.375 ms. The sampled peak was 0.1667 N. The report keeps both readings and integrates normal impulse separately for each strike. Per-millisecond handle wrench means agreed with the two simulated joint reactions. Of 1,542 strike peaks, 1,246 fell outside the 10 ms windows visible to the policy every 50 ms. The audit preserves the original sensor stream and score. Neither sample rate has been validated against hardware.

With [impact refinement on the full test split](trials/four-impact-test-001/), the same policy solved 46/60 episodes and 18/30 pairs. Forty episodes passed under both settings, nine lost a previous success, six gained one and five failed under both. All 60 adaptive runs replayed. The controller received fresh observations, so both dynamics and subsequent controls can change.

```bash
python -m tools.audit_impact_forces --all --full --out runs/deflect-forces.json
python -m tools.check_deflect_physics --out runs/deflect-impacts.json
python -m tools.check_four_deflect --out runs/deflect-physics.json
python -m tools.check_four_cycles --maze deflect --frames runs/deflect-views --out runs/deflect-optics.json
```

### Cycles policy camera

The optional `--share-reset` mode reuses an identical first exposure within a paired Runoff run. The key covers the scene, pose, renderer and scripts. Independent rerendering remains separate and can still fail the strict pixel test.

The [full path-traced Runoff pair](trials/cycles-servo-001/) used the scripted perspective controller with direct joint increments. It completed the solid and hollow trials in 327 and 321 actions. [Both frozen sequences](trials/cycles-servo-001/refine.json) succeeded at 1 and 0.5 ms, and both fell through an opening on the other construction at both steps. Replay here verifies the physics and recorded commands. It does not assert pixel determinism across Cycles renders.

The [camera check](trials/cycles-perspective/verification.json) sampled eight poses during a recorded trajectory. The calibrated tracker averaged 0.595 mm position error, compared with 0.716 mm under panel lighting. Each CPU exposure took 8.6–13.1 s. The two covered positions changed 935 pixels by one intensity level, so covered modes remain disabled for Cycles. The materials, camera and lighting still need matched photographs. There is no physical calibration of wrist or tray dynamics.

The [Astra camera diagnostic](trials/cycles-joint-001/) limited each episode to two model calls to check the image path. Both ended at the call limit. The directory preserves all six distinct transmitted PNGs. The action replays passed, but strict RGB replay failed at the first reset. [Identical scene and pose inputs](trials/cycles-joint-001/variance.json) gave 13 one-level channel differences between the two recorded resets. Three fresh renders matched B. The difference did not change the scripted tracker's route. Its effect on the model is unknown. The [archive audit](trials/cycles-joint-001/comparison.json) reconstructed all four model requests from the archived PNGs. Fresh renders differed at 13 and 16 pixels on two exposures by at most one intensity level. The other four exposures reproduced exactly.

```bash
reasoning-bench replay docs/research/trials/cycles-joint-001
python -m tools.compare_cycles_agent docs/research/trials/cycles-joint-001 --out runs/compare.json
```

### Perspective camera

The [fixed perspective camera](../../tasks/marble_maze/#perspective-camera) shows both grippers and the depth of the openings. The projected size of the board changes with elevation. The [new camera controller](../../examples/perspective_marble.py) refits the four brass corners and accounts for the height difference between the screws and the marble. The first [six development episodes](trials/perspective-001/) on 0, 364 and 833 passed and replayed without rail contacts. These episodes used direct lighting. The illustrated panel lighting uses the same camera pose.

The original hard cover exposed part of a marble near a seam when viewed obliquely. The perspective fixture moves the six shared seams 6 mm toward the lens and keeps both outer edges fixed. The [visibility audit](trials/perspective-001/visibility.json) compares four pairs at reset and again after lifting. It separately renders the ball centre 3, 6, 9 and 18 mm into a covered cell on a copy of the physics state. In these poses, all sampled ball silhouettes stayed hidden and the green goal remained visible. This check covers a level tray. Greater tilts and other approach directions can change the sightlines.

```bash
python -m tools.check_servo_camera --out runs/servo-camera
reasoning-bench replay docs/research/trials/perspective-001
```

In the [panel-lit Astra run](trials/joint-astra-002/) on the same pair as the overhead trial, both attempts reached lift height. The solid marble fell through at 3.622 s. On the hollow trial, the coupling moment reached 0.189 N·m at 0.845 s, exceeding the 0.18 N·m budget even though the peak handle force was only 1.16 N. [The replay audit](trials/joint-astra-002/audit.json) reproduced all 18 decisions and 50 exposures. The model chose different motions on each run. These outcomes do not establish a camera effect.

## Bayonet

The [task](../../tasks/lab/#bayonet) separates choosing an angle from executing a spring-loaded insertion. Two opposing capsule pins rotate under solid retaining lips. A passive hinge and slide constrain the shaft. The 150 g plug must be pressed and turned by contact. A latch counts only when the hand has withdrawn and both pins sustain measured normal loads. This is a synthetic fixture. No measured hardware curve supports the spring, damping, friction or resulting force readings yet.

The [first Astra pair](trials/bayonet-astra-001/) completed one of two opposite 45° turns. One run touched the fixture after seven actions. The other held both pins for 849.75 ms, with 0.929 N on each at the end. Both replayed and all 26 RGB files matched their recorded hashes. The pilot had a redundant 165 mm footer alongside the 180 mm requirement. The scorer always required 180 mm. The current prompt states only 180 mm.

The [calibrated image policy](trials/bayonet-001/) solved all eight 45° runs. Its reset image supplies the angle of the two arcs on the 100 mm plane. The physical calibration uses known camera intrinsics, a fixed approach and a joint interpolation derived from the rail controller. A [shortcut test](trials/bayonet-choice-001/single-pocket.json) supplied just the correct turn direction on seeds 8–19. A fixed 57° command and a finger-force stopping rule each solved 12/12 at both 0.25 and 0.125 ms. The stop itself aligned the pins. The fixed motion peaked at 64.9 N, compared with 19.2 N for the adaptive motion.

**Competing recesses.** From seed 32 onward the plug can seat in either of two locations. We exchange only the teal and silver finishes and the corresponding scoring labels between adjacent seeds. The first loaded silver recess ends the trial. The [visual policy](trials/bayonet-choice-001/) solved 12/12, or six complete pairs, on 32–43. In an [independent control](trials/bayonet-choice-001/detents.json), a signed 60° command seated the farther pins in every case. It solved 6/12 and **zero pairs** at each timestep. Choosing the nearer recess reversed every result. Across 18 comparisons, the seven nonvisual observations before seating matched between twins, as did joint states, hand force and constraint forces through the first loaded contact. The comparison assumes fresh attempts without access to the seed order or prior feedback. It does not show that the visual controller needs online state estimation.

```bash
python -m tools.audit_bayonet_detents docs/research/trials/bayonet-choice-001/detents.json
python -m tools.audit_bayonet docs/research/trials/bayonet-choice-001 --out runs/bayonet-swap.json
```

**Image exchange.** The visual policy solved [all 24 single-pocket variations](trials/bayonet-transfer-001/) on seeds 8–31. On seeds 32–43, [48 replays](trials/bayonet-choice-001/swap.json) reran commands reconstructed from the hash-checked initial RGB. At both 0.25 and 0.125 ms, 12/12 matched images succeeded and 12/12 exchanged images loaded the wrong pocket. The shortest successful hold lasted 461 ms. The same policy also solved [both ray-traced cases](trials/bayonet-cycles-choice-001/) on 32–33. It estimated −49.09° and −28.99° from the two reset images shown in the task guide.

**Astra's release.** [Direct joint control](trials/bayonet-choice-astra-001/) failed on both competing seats despite reaching within 0.23° of each target. On opening the fingers with the tab still depressed, the rising metal hub hit a jaw. We verified all 24 exposures and repeated the failures at half the timestep. For a [diagnostic replay](trials/bayonet-choice-astra-001/release.json) we kept Astra's approach and final wrist target, allowed the hand to rise by reversing 65% of its own compression stroke, then opened and withdrew. At both steps the modified motions held for 608 and 572.75 ms. The original model score remains **0/2**. These two examples isolate a sequence error and provide no evidence that the agent failed to recognize the marked angle.

```bash
python -m tools.audit_bayonet_release docs/research/trials/bayonet-choice-astra-001 --out runs/bayonet-release.json
```

The [first Cycles pilot](trials/bayonet-cycles-astra-001/) also hit the fixture twice on 0–1. Both episodes replayed and the 26 exposure hashes matched. The pedestal renderer changed during the pilot, so these failures are excluded from comparisons between camera types.

**Camera review.** The initial Cycles export drew overlapping faces on the steel pedestal. A continuous annulus now leaves the 11 mm radius bore open. The [inspection](trials/bayonet-optics-001/signal.json) found 1,299 near-black pixels among 3,174 samples in the exposed overhead arc before the change and zero afterward. In the [side view](trials/bayonet-optics-001/full-side.png) the count fell from 573 of 1,462 to zero. Geometry for collision detection is unchanged.

| First Cycles export | Corrected bearing |
| --- | --- |
| ![Dark spokes from coincident faces](trials/bayonet-optics-001/old-top.png) | ![Steel ring around the shaft](trials/bayonet-optics-001/full-top.png) |

**Independent Astra runs.** On the same competing recesses 32–33 a [fresh Cycles pair](trials/bayonet-cycles-choice-astra-001/) solved both cases with direct joint commands. The tip finished opening at 130.7 and 132.7 mm, clearing the rising hub. Both successes and the earlier two MuJoCo contacts [replayed at 0.125 ms](trials/bayonet-cycles-choice-astra-001/finer.json). The actions also changed, so these four trials cannot isolate a renderer effect. A [run on 42–43](trials/bayonet-choice-astra-002/) struck the fixture on 42, then timed out before the first response on 43. The completed episode replayed. That run remains unscored. A [new attempt](trials/bayonet-choice-astra-003/) struck the fixture on 42 and solved 43.

The next Cycles change joins the visible outer guide sections into a machined arc, recesses the hex fasteners and adds texture to the orange grip. [Image checks](trials/bayonet-optics-002/proof.json) on the same poses found that the 95th percentile of the horizontal luminance gradient within the right guide fell from 13.72 to 1.21 levels per pixel. The three reset angles still rounded correctly. This measures the removal of internal seams, with no comparison yet to a physical part.

| Before | Current guide and grip |
| --- | --- |
| ![Visible seams in side view](trials/bayonet-optics-002/before-32-0-side.png) | ![Continuous wall in side view](trials/bayonet-optics-002/final-32-0-side.png) |

### Bayonet spring calibration

The [next fixtures](../../tasks/lab/#spring-load-and-covered-gates) present the same view to two different springs. The starting preload is 2.259 N in both, or 0.7875 N after the plug's weight. A 238 N/m spring at 4.5 mm and a 126 N/m spring at 8.5 mm both predict 1.8585 N. The evaluator measures vertical contact forces on the actual seating faces. A pin wedged against an edge cannot substitute that reaction for vertical support.

The [first eight trials](trials/bayonet-load-001/) covered both wrist directions, both seat orders and both springs. Within every pair, both image hashes, the logged arm state and the pad traces matched through the initial clamp. A downward stroke separated the rounded fingertip readings. The calibrated policy uses only the first oblique exposure and the sum of the two downward force readings after pressing. It chooses the shallow seat above 3 N of upward force. The same policy succeeded on [two Cycles cases](trials/bayonet-load-cycles-001/). Images also diverged after pressing, so this experiment does not establish that tactile input is indispensable.

The [32-run exchange](trials/bayonet-load-001/touch.json) reconstructed the policy commands from the original reset PNG and exchanged only the two fourth-command fingertip readings. At both 0.25 and 0.125 ms the matched inputs solved eight of eight. Each of the eight exchanges missed the load target at both steps. Final supports were about 1.354 or 2.810 N after an exchange, compared with 1.858 N for the correct seat.

```bash
python -m tools.audit_bayonet_load docs/research/trials/bayonet-load-001 --out runs/touch.json
```

In the [first transfer](trials/bayonet-load-transfer-001/) the policy solved 12/16. At ±57° the tab obscured the inner edge. Both image estimates rounded to 56° in magnitude. Seed 82 ended with 0.31 N against an edge even though both pins appeared to support the requested weight. The [revised policy](trials/bayonet-load-rim-001/) estimates the angle using the outer 5 mm of the shelf, away from the tab. It solved 16/16 on the same fixtures after that change. These cases are now calibration data.

[Astra](trials/bayonet-load-astra-001/) solved seed 64 with a 777 ms hold. On 65 it issued a vector containing 24 radians on joint seven and a 600.9 mm gripper opening. Validation rejected it before execution. Both traces replayed. That failure concerns command formatting and cannot establish a failure of physical inference.

### Controlling the release

In [64 development replays](trials/bayonet-load-001/release.json) the gripper could keep pulling upward after the pins seated. The highest 10 ms mean support was 20.42 N. Ending the upward stroke 0.1 mm lower for the shallow seat and 0.6 mm lower for the deep seat brought it to 3.37 N. All eight gentle motions succeeded at both steps. Opening abruptly from full compression solved four cases at 0.25 ms and five at 0.125 ms. Seed 64 crossed the angular tolerance on refinement.

Seeds 88–95 use a 6 N limit over each 5 ms window. This is a sensitivity test calibrated on the earlier motions. No physical damage limit has been measured. The [original release](trials/bayonet-fragile-control-001/) overloaded five times and solved no complete pair. The [gentler release](trials/bayonet-fragile-001/) solved all eight, with a highest 5 ms mean of 4.774 N. In the [Astra pair](trials/bayonet-fragile-astra-001/) the first attempt met the load requirements but stopped at −49.431°, just outside the ±0.4° accuracy requirement. The other issued an invalid joint vector.

### Covered interlocks

The two [stationary gate inserts](../../tasks/lab/bayonet_load.py) independently restrict how high a pin can be at two locations along the turn. Each group of eight crosses all four gate patterns with both spring rates. In the [first group](trials/bayonet-interlock-001/) the calibrated actor solved 8/8. The [Astra pair](trials/bayonet-interlock-astra-001/) ended once with an invalid joint command and once at the red stop. A critic then found a fixed motion that let the mechanism guide the pins through every combination. Our [sweep control](../../tools/audit_bayonet_gate.py) gives the correct spring and signed final angle to the controller, then applies the same path through both gates.

The [second fixture](trials/bayonet-ledge-001/) puts a steel ledge just ahead of each gate. In the eight runs on 128–135 both camera streams had identical hashes for the first four decisions. After compression the controller reads the spring response, then probes each gate with a short turn and backs out if the combined finger normal rises past 16.5 N. It solved all eight in 12–18 commands. This is a calibrated control. Other passive strategies may still work.

| Covered shaft at reset | Panda probing the first obstruction |
| --- | --- |
| ![Covered spindle and both seat markings](trials/bayonet-ledge-001/bayonet-0128/observation-0-0.png) | ![Fingers holding the compressed tab](trials/bayonet-ledge-001/bayonet-0128/observation-5-0.png) |

The same controller passed [24 further fixtures](trials/bayonet-ledge-transfer-001/) and [four with Cycles cameras](trials/bayonet-ledge-cycles-001/). [Astra on 128–129](trials/bayonet-ledge-astra-001/) passed 128 and hit the stop on 129. [Both remaining gate layouts](trials/bayonet-ledge-astra-002/) ended at the stop. These four use one spring.

The [pin clearance audit](trials/bayonet-ledge-001/clearance.json) replayed ten trajectories at 0.25 ms, 0.125 ms and 0.125 ms with firmer guides. All outcomes held. In the one successful Astra trial, the pins cleared both ledges and gates by at least 0.38 mm. That motion gives no evidence that the agent sensed either obstruction. The pins did [graze the shallow rim](trials/bayonet-ledge-001/rim.json) for 264 ms before loading the deep seat. Tightening the rim contact time constant from 4 to 1 ms moved the peak normal reaction from 11.83 to 15.02 N at the 0.25 ms step. Physical force calibration remains open.

```bash
python -m tools.audit_bayonet_ledge --out runs/clearance.json
python -m tools.audit_bayonet_ledge --rim-only --out runs/rim.json
```

### Enclosed guide cameras

| Original Cycles | Continuous guard | First press from the side |
| --- | --- | --- |
| ![Dark radial seams in the cover](trials/bayonet-ledge-001/old-128-0-top.png) | ![Two enclosed steel guide covers](trials/bayonet-ledge-001/final-128-0-top.png) | ![Fingers gripping the orange tab](trials/bayonet-ledge-001/final-128-4-side.png) |

These are the policy PNGs on seed 128. The new guard eliminates the dark radial seams. [Camera checks](trials/bayonet-ledge-001/optics.json) found that none of 4,024,320 primary rays reached a concealed gate through the guard, yet changing the inserts still changed pixel values. Omitting the inserts from the optical scene removed that clue. All 16 images across four layouts, two matched poses and two views agreed pixel for pixel within each pose and view. Subsequent contact can change the pose. Neither the surface finish nor the optics have been matched against a physical fixture.

The [machined camera run](trials/bayonet-ledge-machined-001/) delivered 120 exposures on seeds 128–131. All four joint trajectories matched the original Cycles trials. The [molded finish study](trials/bayonet-ledge-molded-001/materials.json) kept the lens, lighting and poses fixed while varying the tab and finger materials. Both views at reset and after four commands in the integrated renderer matched the selected prototype pixel for pixel on seed 128. The [contact check](trials/bayonet-ledge-molded-001/geometry.json) measured 0.043 mm maximum MuJoCo penetration versus 0.086 mm visual overlap, at most 0.21 pixels in these views. The grip bevel lies outside the contact patch. The fine rubber ribs and finish are visual details.

The [molded controller run](trials/bayonet-ledge-molded-001/) also reproduced the four trajectories with 120 new exposures. The [fixed-focus comparison](trials/bayonet-ledge-lens-001/lens.json) added matching bench surroundings in both cameras and a nine-blade aperture at f/7.1. Focus stays on the work surface at Z = 117 mm throughout every episode. In the [side image sent to the policy](trials/bayonet-ledge-lens-001/bayonet-0128/observation-0-1.png) the robot base in the background is softer. On the four reset layouts the calibrated controller still selected the correct signed angle. The lens parameters are a simulation choice.

### Joint names in the model reply

With [named servo commands](../../tasks/lab/README.md), Astra solved [both spring trials](trials/bayonet-load-named-astra-001/) and overloaded [both fragile seats](trials/bayonet-fragile-named-astra-001/). The 5 ms reactions at termination were 6.52 and 6.09 N against a 6 N limit. Every submitted command in these four trials passed validation. These are fresh model trials, so the change in outcomes cannot be attributed to the schema alone.

On the [first covered guides](trials/bayonet-interlock-named-astra-001/) Astra reached the action budget on 96 and hit the stop on 97. On [128–129](trials/bayonet-ledge-named-astra-001/) it touched the housing on 128 and solved 129 in 16 actions. Both [130 and 131](trials/bayonet-ledge-named-astra-002/) ended at the stop. On 129 the pin hit the second gate during action seven. After the next observation the agent backed up from 35° to 28° and increased compression from 4.3 to 12.3 mm before crossing. The [result held at both time steps and with firmer guides](trials/bayonet-ledge-named-astra-001/clearance.json). Its 5 ms seat reaction reached 16.05 N. This variant has no fragile-seat limit.

```bash
run=docs/research/trials/bayonet-ledge-named-astra-001
python -m tools.audit_bayonet_ledge --run "$run" --out runs/named-clearance.json
python -m tools.transfer_bayonet "$run/bayonet-0129/episode.json" --out runs/gate-transfer.json
```

Replaying [the successful 129 commands](trials/bayonet-ledge-named-astra-001/transfer.json) with only the gates changed gave zero successes in the other three layouts at either step. On 128 the motion ended without seating. On 130 and 131 the hand overloaded. This measures sensitivity to the guides. It does not identify which observations drove Astra's decisions.

### Can the gripper follow the guide passively?

The [first sweep](trials/bayonet-ledge-001/sweep.json) worked on all eight original interlocks. Each of three variants worked on only two of eight ledge fixtures at each integration step. A second motion reversed the wrist from 14° to 6° before lifting. The same reversal can leave the pins on different sides of a ledge depending on earlier contact. That path traversed all eight ledge fixtures with the standard pads.

The [paired material test](../../tasks/lab/#fingertip-friction) repeats each layout with sliding friction 0.7 and 1.1. On seeds 160–175, [the fixed reversal](trials/bayonet-grip-sweep-001/) solved 10/16 and both members of 2/8 pairs. Five trials overloaded the hand and one stopped short. The [controller that checked both gates](trials/bayonet-grip-001/) solved 16/16 and 8/8 pairs.

An independent reviewer found another shortcut. The rounded left pad reading after pressing was 9.2–9.3 N on one material and 9.7–9.8 N on the other. [Selecting a trajectory once](trials/bayonet-grip-sweep-001/press-selection.json) from that reading and the spring response recovered 16/16 retrospectively. The `PressSweep` controller reproduced each selected command using only the reset image and fourth-command readings. The two camera hashes matched across all 16 cases for the first three decisions. After clamping, two distinct image pairs appeared. This calibration result leaves open how well it transfers. The task still admits success without reacting to the individual gates.

The [clearance calibration](trials/bayonet-ledge-001/calibration.json) raised the crossing by 0.5 mm, shortened the final wrist turn by 0.2° and opened the jaws 0.4 mm lower. Across eight layouts and three solver settings the revised controller avoided all ledge contacts and reduced the highest 5 ms seat reaction from 20.93 N to 5.19 N. Each test reused the recorded initial image and recomputed pad readings during motion. All used one seat order and one turn direction.

[Clearance](trials/bayonet-grip-clearance-001/) solved all 16 material cases with live observations. On seeds 176–191, [PressSweep](trials/bayonet-grip-press-transfer-001/) solved 16/16 with the opposite seat order, again using no readings after the press. These results rule out using this family alone as a test of feedback during the turn.

With the machined cameras and named joint targets, [Astra](trials/bayonet-grip-machined-astra-001/) solved both 160 and 161 in 20 and 12 commands respectively. Both use a soft spring and both gates allow the high path. [Frozen replays](trials/bayonet-grip-machined-astra-001/clearance.json) reproduced both successes at 0.125 ms and with firmer guides. The 5 ms peak seat forces across all six simulations ranged from 3.72 to 5.06 N.

With the stiffer spring, [Astra on 168–169](trials/bayonet-grip-machined-astra-002/) solved 168 in 14 commands and hit the stop on 169. With the [molded camera on the earlier ledge pair](trials/bayonet-ledge-molded-astra-001/), Astra solved 128 and overloaded the hand on the first move on 129. These small independent runs do not isolate an effect of camera finish.

### Linking a hidden gate to the final seat

In the [keyed cartridge](../../tasks/lab/#keyed-cartridge), the two members of a pair require different final wrist angles even when the grip and spring are identical. A single insert changes both the second obstruction and a seat underside. A controller that can pass the gates passively must still find the correct destination.

The [visibility check](trials/bayonet-cartridge-001/rays.json) sampled 6,190,144 rays across eight fixtures and both cameras at reset. It repeated that count at 14.25 mm travel with an inscribed cylinder in place of the rectangular handle. No ray hit a gate or the 4 mm extension through the installed spindle and covers. Isolating these internal parts gave positive counts in every view. The camera export omits the collision body to keep it out of indirect light as well.

On 224 and 225 the [destination control](trials/bayonet-cartridge-001/destination.json) replayed the same gate maneuvers and changed only the final port selection. At both 0.25 and 0.125 ms the correct choice supported approximately 1.858 N. The opposite choice supported 1.354 N and missed the target. Each comparison reused a common reset image and recomputed the public pad readings during motion.

| Live control on seeds 224–239 | Episodes | Complete pairs | What determines the seat |
| --- | ---: | ---: | --- |
| [PressSweep](trials/bayonet-cartridge-press-001/) | 8/16 | 0/8 | Initial image and press |
| [Clearance](trials/bayonet-cartridge-clearance-001/) | 8/16 | 0/8 | Initial image and press, with later feedback used for traversal |
| [Cartridge](trials/bayonet-cartridge-001/) | 16/16 | 8/8 | Initial image, press and second gate reaction |

Within [each pair](trials/bayonet-cartridge-001/pairs.json), the initial observations, RGB hashes, pad readings and actions matched until the probe on command seven or ten. After the probe, the sum of the two rounded normal forces was 15.9–16.1 N on the clear path and 17.6–17.7 N on the blocked path. The images can also change at this point. Clearance and Cartridge followed identical trajectories through both gates. Their final four commands differed only when the deeper seat moved under teal. Both controls that ignored the second gate for seat selection missed the target load on eight trials. This result rules out the tested one-press strategy on these pairs.

With the molded camera, [Astra on 224 and 225](trials/bayonet-cartridge-molded-astra-001/) solved 224 in 20 commands and made forbidden fixture contact on 225 after 15 commands. It [solved 226 and 227](trials/bayonet-cartridge-molded-astra-002/) in 17 and 20 commands. That gives three of four episodes and one of two complete pairs. All four initial image pairs had identical hashes. On the earlier ledge fixtures the [fixed aperture controller](trials/bayonet-ledge-lens-001/) reproduced both successes and all motor trajectories.

On 224 the summed normal reading rose from 15.9 to 34.6 N on command 13. After the new observation Astra reversed and lifted the plug before crossing the second gate. On 225 it passed low and reached the correct 88° port but contacted the fixture while opening. On 226 the wrist turned about 46° while the plug stalled near 35°. The controller could see the hand and read its joint angles, but plug yaw was available only to the evaluator. On 227 the final crossing, port selection and withdrawal came in one batch. The recordings show corrections after new observations without isolating the role of vision versus finger readings.

The [frozen commands from 224](trials/bayonet-cartridge-molded-astra-001/transfer.json) succeeded on 224 and 227 at both time steps. They exhausted the 20-command budget on 225 and 226. For this controller the sequence transferred across the two first-gate settings only when the second gate and the seat assignment remained the same.

### Guide loading during the turn

The [independent contact audit](trials/bayonet-grip-clearance-001/loads.csv) reconstructs the world-frame wrench on both pins. It includes the lever arm from each contact to the spindle, the local contact moment and the orientation of the contact frame. The guide totals include the two gates, the thin ledges and the ceiling. Final seat loads are recorded separately. All columns except `seat_5ms_n` that report forces or torques use peak magnitudes of 20 ms means. The `guide_sum_n` column sums individual force magnitudes before averaging.

On the earlier grip fixtures, limits of 12 N axial force and 0.42 N·m yaw torque retained all 16 Clearance trajectories and both machined-camera Astra trajectories. Every Sweep and retrospectively selected PressSweep trajectory exceeded at least one limit. Eight Sweep trajectories were reused in the selection, giving 42 unique trajectories in the 50 nominal rows. All eight selected replays at 0.125 ms retained their classification. We chose the limits after examining these controls. They define a simulated handling requirement. They cannot establish that an agent used feedback.

```bash
python -m tools.audit_bayonet_wrench docs/research/trials/bayonet-grip-clearance-001 \
  --seeds 160 161 --out runs/clearance-loads.csv
python -m tools.audit_bayonet_wrench docs/research/trials/bayonet-grip-sweep-001/press-selection.json \
  --seeds 160 161 --step-ms 0.125 --out runs/press-loads.csv
```

In the new [guide-limited trials](trials/bayonet-guide-limit-press-001/) PressSweep exceeded the axial limit eight times and the torque limit eight times. The evaluator stopped each motion on the first violation. Peak loads in these truncated trials cannot be compared directly with those of the complete unconstrained trajectories. [Cartridge](trials/bayonet-guide-limit-001/) retained 16/16 episodes and all eight pairs. Each scene and trajectory matched its corresponding earlier run exactly. Only the instruction and load monitoring changed.

When [all four Astra sequences from 224–227](trials/bayonet-guide-limit-lens-astra-001/frozen.json) were replayed under the new handling specification, each exceeded the torque limit at both integration steps. On the [first fresh pair](trials/bayonet-guide-limit-lens-astra-001/) Astra received the new instruction and fixed-focus RGB. It exceeded 0.42 N·m on command six of 288 and 12 N on command eight of 289. The frozen experiment holds the commands constant. The fresh runs change both the instruction and the optics.

On [the next two fresh Astra trials](trials/bayonet-guide-limit-lens-astra-002/) the arm exceeded the torque limit once and missed the seating load once. Across these four trials Astra solved neither pair. The earlier unconstrained [226 and 227 audit](trials/bayonet-cartridge-molded-astra-002/clearance.json) reproduced both seatings at all three integration steps and with firmer guides. These are separate handling conditions.

The [Cartridge transfer run](trials/bayonet-guide-limit-transfer-001/) solved 15/16 episodes on the positive-turn fixtures 320–335. On 323 one pad unloaded while the other carried almost the entire normal force. The controller mistook this for a blocked gate and exceeded the torque limit. The revised TwoPads controller checks the individual contacts and the direction of the vertical reaction. It solved [16/16 on the development fixtures](trials/bayonet-guide-limit-twopads-001/) and [16/16 on 336–351](trials/bayonet-guide-limit-twopads-002/). These are calibrated controllers. The second group exercises the same mechanism at a different angle.

## Reversing Rail

The [new mechanism](../../tasks/lab/#reversing-rail) separates two problems. First the Panda must determine how its hand motion translates into output motion. Then it must brake the output without leaving the load swinging. A calibrated slow glide solved the previous damper challenge without ever engaging the damper. Here a fixed final handle position cannot cover both transmission signs. The output must lie near +85 mm on the first pair and the handle has to finish on opposite sides. A one-delivery rule ends an attempt on the first cleared release, including a miss.

The 120 g input slide and the 260 g output carriage move on parallel guides 80 mm apart. A 90 g suspended bar is attached to the output. A passive MuJoCo joint equality couples travel in both directions. The signed gain and suspended inertia are fixed at reset. This is an idealized transmission with a compliant constraint and no simulated gear teeth or backlash. A constraint error above 1 mm rejects the trial. Only the Panda is actuated.

The [first RGB controller](trials/rail-control-001/) moves the rear handle 12 mm. Both camera files matched between the twins at reset and after each of the first three commands. The first moving shot disclosed the sign and magnitude of travel. At both 0.5 and 0.25 ms integration, the matching finishes passed on seeds 0–1. Exchanging the finishes failed even when a second attempt was queued. On seeds 2–7 every delivery ended within 1.05 mm of its target. **All six missed the swing requirement.** The controller reused the original timing and scaled the wrist path by the desired travel.

The independent difficulty reviewer found a simpler strategy. [Gentle](../../examples/reversing_rail.py) compares the blue carriage before and after a 1.5 mm probe, snaps the estimated motion to a signed ratio and glides for 1,480 ms. A small direction-dependent correction during withdrawal brakes the cart. This uses the camera but ignores both the pendulum angle and its inertia. The two withdrawal offsets were selected on seeds 0–7. We froze them before testing seeds 8–31.

[Astra on the first pair](trials/rail-astra-001/) moved the handle in the correct direction both times. It landed the output within 0.668 mm of the target on both attempts. The load was still swinging at 9.752° and 2.392° on release. Neither attempt registered a stable hold. Both command histories replayed and the 52 saved images matched all 18 requests.

With [Cycles window lighting](trials/rail-window-astra-001/), Astra succeeded on seed 1 after ten commands. On seed 0 it placed the cart within 0.027 mm but the contact deadline expired. Its longest continuous hold was 225 ms against a 250 ms requirement. Both trajectories replayed and 37 saved camera files matched the 13 calls. These were independent model runs. The difference in outcomes cannot be attributed to lighting alone.

On clean MuJoCo images [Gentle](trials/rail-gentle-001/transfer.json) inferred the signed gain in 32/32 episodes and solved 8/8 development and **23/24 transfer episodes**. It solved 11/12 transfer pairs. Seed 13 breached the 1° limit during the hold. All 32 outcomes persisted when the integration step was halved. This task requires opposite decisions on visually matched starts, yet the calibrated strategy needs no estimate of the hidden inertia.

Using [dim camera noise](trials/rail-dim-001/transfer.json) with noise seed 157, the same controller read all 32 directions correctly. It identified the magnitudes in 18/32 cases and solved 17/32, including **14/24 transfer episodes and 6/12 transfer pairs**. Every wrong magnitude caused a missed delivery. The same outcomes reproduced at half the timestep. One simulated noise draw cannot establish performance under real lighting. To check a saved run with both views and `--save-frames`, use `python -m tools.check_reversing_rail runs/rail-glide --out runs/rail-audit.json`.

### Slotted transmission

The [next eight development runs](trials/rail-slot-001/) replace the coupling with a passive, two-sided tendon limit. Output travel minus signed input travel is free between −4 and +4 mm. The linkage error now measures excess beyond those limits. A 1.5 mm input probe leaves the output still on the initial pair. The new controller takes a 10 mm probe, estimates the gain from the blue carriage and adjusts the endpoint for the loaded side of the slot. On the forward approach it pauses for an additional 240 ms. It corrects the wrist during withdrawal to avoid sending the driver into the opposite face.

All eight deliveries landed within 0.224 mm. **Four of eight passed** and both matched pairs with unit gain succeeded. The two other pairs missed the hold. Two failures also had input speeds above 5 mm/s. Both initial twins passed at 0.5 and 0.25 ms integration. Removing the forward pause failed at both rates. All eight nominal trials replayed and the 104 saved images matched their request digests. The slot is a model of backlash. No measured impact or clearance data are available for this fixture.

On [seeds 32 and 33 with paired exposures](trials/rail-slot-astra-001/), Astra sent 12 commands on each and placed the carriage within 1.342 mm on both. Residual angles were −5.558° and −3.530°. The first input was still travelling at 10.617 mm/s. Both missed the hold. Replay verified the commands, and all 61 images matched the 21 requests.

On [seeds 40–63](trials/rail-slot-transfer-001/transfer.json), the frozen controller identified every gear ratio. All 24 deliveries ended within 0.696 mm of the target. It solved **6/24 episodes and 2/12 pairs**. At the final sample, 16 exceeded an angular bound and nine exceeded the driver speed limit. These counts overlap. A replay at 0.25 ms changed three outcomes. Seeds 50 and 63 passed at the finer step and 57 failed. All original motor commands were reconstructed from their saved side images.

The [passive drive audit](trials/rail-slot-001/passive.json) starts the handle at 240 mm/s with no hand contact. Across 64 launches from the centre or the other flank, the first loaded tick agreed with the analytical arrival to within one integration step. The audit found no unexplained energy increase. From 0.5 to 0.0625 ms, matched carriage speed changed by up to 0.91% and impulse by 3.07%. **Peak slot compression changed by up to 27.21%.** Six seeds changed overload classification during additional high-speed tests at 0.85 or 1.15 m/s. Those two speeds were selected after a sweep. These stress cases test the numerical limit, separate from the scored rollouts. Reproduce with `python -m tools.audit_rail_slot --out runs/rail-mechanics.json`.

### Shuttle

[Shuttle](../../tasks/lab/#shuttle) adds a spatial subgoal and a reversal. The index position and drive direction are visible in RGB. The hidden return clearance varies within a pair. The integration step is 0.25 ms because the preceding drive audit found sensitivity at 0.5 ms. The timer, route and red stop are checked on each integration tick.

**Could a fixed sweep cover both clearances?** On the prototype, a reviewer drove to −40 mm, then +91 mm, pulled back to +80 mm and released. With the stop 5 mm beyond the target, both seeds 64 and 65 passed at 0.25 and 0.125 ms. Moving the physical collar 2 mm closer intercepted the short-clearance attempt at both steps. The other twin still passed. That rules out one shared trajectory. No general requirement for feedback has been established.

The [visual controller](trials/rail-shuttle-001/) solved both development pairs at both timesteps. It used the arrow to orient its first trip. The first five image pairs and the arm and pad observations up to the amber index matched across each pair of twins. After reversing, swapping just the side image at decision six exchanged the remaining motor commands. The [eight exchanged runs](trials/rail-shuttle-001/transfer.json) all failed. The short-clearance cases hit the stop and the others missed the delivery. Pad readings can also change after reversal.

[Astra on seeds 64 and 65](trials/rail-shuttle-astra-001/) visited the amber index on both attempts. It held there for 595 and 544 ms respectively. On the first attempt the carriage reached 85.114 mm with the pendulum still moving at 1.75 rad/s. On the second it struck the end stop. Neither attempt qualified for a single tick of stable delivery. Both runs used direct joint commands and paired side exposures. One pair gives little information about a model's general success rate.

The [unchanged RGB controller on seeds 68–95](trials/rail-shuttle-transfer-001/transfer.json) decoded the direction, index position and return clearance correctly in all 28 episodes. It visited every index and delivered 9 loads, solving both twins in 2 of 14 pairs. All 19 misses came during delivery. Replaying the same commands at 0.125 ms changed seed 90 to a success. The controller's accurate readings and imperfect transfers separate a motion-control problem from a reading error in this sample.

**What failed at release?** All 19 misses ended within 0.303 mm of the target with the carriage moving at most 0.002 mm/s. The pendulum exceeded the 1° limit on 18 of them. Of those, 15 also exceeded 12°/s. The remaining miss, seed 90, ended with the rear slider still moving at 7.91 mm/s against a 5 mm/s limit. These are final samples, so they cannot establish which threshold failed first.

Grouping the [transfer records](trials/rail-shuttle-transfer-001/transfer.json) by [concealed ballast depth](../../tasks/lab/rail_shuttle.py) gives **0/14 deliveries at 15–24 mm and 9/14 at 60–69 mm**. The four development cases all used 66.45 mm. Index and target positions also varied across pairs. A useful follow-up is to keep both positions fixed, move the ballast alone and measure whether reading the swing during the outbound trip improves braking.

### Matched ballast

The [crossed fixture](../../tasks/lab/#matched-ballast) isolates ballast depth within each pair. The two calibration routes differ in drive direction. Their concealed inserts sit 20 and 66.45 mm below the pivot, giving estimated free periods of 377 and 518 ms. These are small-angle predictions from the simulated inertia.

The [original controller](trials/rail-ballast-blind-001/) measured clearance correctly and solved the four deep loads only. At decision six, [Swing](trials/rail-ballast-rgb-001/) also compared the red band's position with the pivot. It selected a different pause and transport time for the shallow loads. Both controllers had identical commands through the reversal. Swing solved 8/8 on these calibration routes. The timing table was calibrated using simulated responses from these routes.

| Same short slot, after reversal | Same long slot, after reversal |
| --- | --- |
| ![Short slot, upper load](trials/rail-ballast-rgb-001/reversing-rail-0096/observation-5-1.png) | ![Long slot, upper load](trials/rail-ballast-rgb-001/reversing-rail-0098/observation-5-1.png) |
| ![Short slot, lower load](trials/rail-ballast-rgb-001/reversing-rail-0097/observation-5-1.png) | ![Long slot, lower load](trials/rail-ballast-rgb-001/reversing-rail-0099/observation-5-1.png) |

**Is estimating swing necessary?** A reviewer found a gentler approach. Take up slack before each long movement and branch on the two finger impulses at decision eight. At the positive-drive calibration route the rounded readings were 1.29 and 1.26 N s for a short slot, 1.27 and 1.27 N s for a long slot. This [control](trials/rail-ballast-contact-001/) solved 4/4 without using camera readings. The archived policy name is `public.py:Policy`. [TakeUp](../../examples/rail_shuttle.py) reproduces its exact decisions from the public impulse readings on that route. This is a useful diagnostic of sensitivity to inertia, with an alternative solution that never estimates it.

On [two live Astra attempts](trials/rail-ballast-astra-001/) both loads reached the amber station and then struck the red stop at 88.034 and 88.052 mm. All 64 input exposures matched the saved image hashes. A separate [frozen replay](trials/rail-ballast-rgb-001/transfer.json) retained all eight Swing deliveries after halving the integration step to 0.0625 ms. Swapping the side image at decision six between loads changed the selected timing and caused eight misses at 0.125 ms. This isolates what Swing uses. The impulse control shows that other strategies remain possible.

On [24 transfer episodes](trials/rail-ballast-transfer-001/transfer.json), Swing read the arrow, station and clearance correctly every time. It identified the load regime in 23/24 trials and visited every station. It delivered 12/24 loads, solved 3/12 pairs and completed none of the six groups. Halving the step changed seed 115 to a success. Eleven of the original misses followed correct readings of all four variables.

### Hurdle

The impulse-only solution above worked by keeping the pendulum nearly vertical. A 3 mm wide ridge attached to the ruler now blocks that path. The [fixture](../../tasks/lab/#hurdle) tests how a moving rectangle fits past an obstacle and how to brake the resulting swing. All success predicates for Shuttle still apply.

The [calibrated controller](trials/rail-hurdle-001/) starts from the first five joint commands of an earlier Astra attempt on Shuttle 65. It then probes with the same sixth command on both loads. The rounded normal impulses were 0.70 and 0.67 N s on the short slot, 0.68 and 0.68 N s on the long slot. A separate motion for each slot brought the load over the ridge and stopped the swing. This controller knows the calibration layout. It never reads the hurdle position from the images.

The [geometry audit](trials/rail-hurdle-001/crossing.json) clips all four edges of the rotated collision rectangle to the width of the obstacle on every tick. The minimum vertical gaps were 1.742 and 1.287 mm. Both deliveries held for 331 ms. At half the timestep both still succeeded. Exchanging the trajectories kept both crossings clear and caused one end-stop impact and one failed delivery. Both original Shuttle trajectories struck the ridge at both timesteps.

When [only the obstacle moved](trials/rail-hurdle-001/positions.json), the same trajectories hit it in six of eight replays. A 4 mm shift to the right blocked the short-slot trajectory and a 5 mm shift to the left blocked the long-slot trajectory. One motion per clearance therefore fails across these placements. Other approaches might cover more positions.

In the first [live Astra pair](trials/rail-hurdle-astra-001/) the first attempt exceeded the simulated hand load limit on its first movement. The other held the amber index for 417.5 ms, then hit the ridge. Its peak swing was already 27.3°. A large angle at the wrong time can still produce a collision. Both trials replayed and all 25 camera exposures matched. The first impact peaked near 599 N in simulation. No hardware evidence supports this peak force estimate.

The [eight live position trials](trials/rail-hurdle-positions-001/) reproduced every shifted trajectory up to termination. Only seeds 136 and 139 passed. Across four obstacle locations the policy completed zero pairs. The replay check covered all 138 camera files. At [0.0625 ms](trials/rail-hurdle-positions-001/finer.json), all eight outcomes held. The smaller of the two successful gaps measured 0.347 mm. The separation sampled just after first contact varied more, so a negative gap here should only be used to identify an intersection.

A stronger [finger-impulse controller](trials/rail-broad-001/) completed **10/10** runs on 128–129 and 132–139, including all six earlier collisions. It chooses between two calibrated swings using finger feedback alone. A reviewer replaced all five ridge locations with a single 21 mm obstacle spanning X = 29.5 to 50.5 mm. Both [short](trials/rail-broad-001/broad128.jsonl) and [long](trials/rail-broad-001/broad129.jsonl) motions cleared the entire strip at both integration steps, with a smallest sampled gap of 0.820 mm. Varying the ridge position in this range leaves a solution that ignores the camera.

The [independent sweep audit](trials/rail-hurdle-001/sweep.json) bounded separation between samples assuming linear interpolation of carriage position and angle. Lower bounds for the original successful 128 and 129 runs were 1.447 and 1.052 mm. The Astra failures involved different contacts. Halving the step from 125 to 62.5 microseconds changed the peak simulated hand normal on 128 from 599 to 566 N and the ridge normal on 129 from 892 to 880 N. At the latter impact the tangential force reinforced sliding even though total contact power was negative. The terminating step captures only part of the impulse. These values are solver diagnostics. Reproduce with `python -m tools.audit_hurdle_sweep --out runs/sweep.json`.

Two further Astra pairs used the f/3.2 camera. [Ballast](trials/rail-lens-astra-001/) ended in a hand overload and an end-stop strike. [Hurdle](trials/rail-hurdle-lens-astra-001/) ended in a ridge strike and an end-stop strike. All four replayed and the 104 exposure hashes matched. These small samples do not isolate an effect of optics on success.

Using the [machined guides](trials/rail-machined-001/), the finger-impulse controller solved Hurdle 128 and 129. Both command logs replayed and the hashes of 50 delivered images matched. The controller does not use these images for decisions.

### Panda fingertip contact

A visual review flagged solver contacts outside the rounded tip of the Panda finger. Projecting the original collision box onto the rubber mesh on a [0.025 mm grid](trials/rail-fitted-001/footprint.json) put 6.8% of its face outside the visible outline. The [fitted prism](../../tasks/lab/rail_pad.py) stays inside the sampled outline and retains 95.9% of the support within 0.2 mm of the nominal gripping plane. About 18% of the prism face still spans recesses deeper than 1 mm. Its flat contact surface is an approximation for this handle.

The [contact replay](trials/rail-fitted-001/contact.json) measured each loaded jaw contact against the closest triangle of the visible finger. It used the same two [direct-drive Astra trajectories](trials/rail-window-astra-001/) for each profile. The original scenes and recorded motion reproduced exactly on the collection machine. At 0.5 ms, the worst distance fell from 2.601 to 0.070 mm across the two trials, with 55,530 loaded points on the fitted pads. At 0.25 ms the worst fitted distance was 0.0603 mm. The first run timed out and the second succeeded at both steps with both pads.

Carriage motion changed by at most 0.021 mm. Instantaneous hand loads differed by over 3 N for a cumulative 187.5 ms in the second run at 0.5 ms. Averaging over 10 ms left differences up to 1.46 N. On the [four Shuttle development runs](trials/rail-fitted-001/transfer.json), the fitted pads scored 3/4 at 0.25 ms and 4/4 at 0.125 ms. Seed 66 changed from a missed delivery to a 313 ms hold. This sensitivity warrants keeping results separate.

The [camera review](trials/rail-fitted-001/evidence.json) also compared materials at fixed poses. In the first side view sampled for this comparison, changing the visible fingertip from graphite to matte rubber reduced the 95th percentile of interior pad brightness from 63 to 42 on a 0–255 scale. Real pad deformation, force traces and appearance still require matched hardware measurements.

On [two new direct-drive Astra episodes](trials/rail-fitted-window-astra-001/) with the fitted pads, window lighting and paired exposures, one attempt touched the fixture and the other timed out at 85.1 mm. On [the reversed Shuttle pair](trials/rail-shuttle-fitted-astra-001/) both attempts reached the index. They ended at 86.622 and 84.790 mm with the pendulum 3.82° and 4.74° from vertical. The limit was 1°. All four trajectories replayed and the 101 recorded input image hashes matched. These are new model decisions, so differences from earlier attempts cannot be attributed to pad geometry alone.

**Why two seemingly stationary releases failed.** The jaw opened while sliding up the handle. On Shuttle 90 a single loaded tick supplied 2.411 mN s along the drive axis. At the final command boundary the 120 g slider still travelled at 7.91 mm/s. On fitted seed 66 it travelled at 7.49 mm/s. The [withdrawal audit](trials/rail-fitted-001/release.json) compares the original movement with `OpenFirst`, which holds all seven joint angles and opens the jaw to 48 mm for 110 ms before lifting. The extra command costs 160 ms with settling. Loaded recontacts fell from 37 to 4 and 31 to 3 respectively. Both loads passed with the staged release at 0.25 and 0.125 ms. Neighbouring controls retained one miss and one success. The original profiles change outcome at the finer step, so final speed remains a numerical sensitivity.

```bash
python -m tools.audit_rail_release docs/research/trials/rail-shuttle-transfer-001 \
  docs/research/trials/rail-fitted-001 --out runs/release.json
```

## Pendulum Dock

The [window-lighting trial](trials/pendulum-window-001/) scored 1/2 with the registered visual controller, as did [the original lighting](trials/pendulum-motion-cycles-001/). The controller changed its timing on seed 64 and missed the hold again. Both new trajectories replayed and all 37 transmitted camera images matched their request records. [Compare the policy frames](../../tasks/lab/#window-lighting-for-both-rail-tasks) from the same probe.

The [task](../../tasks/lab/#pendulum-dock) tests whether the robot can identify a hidden swing period and brake a moving load. The [mechanism](../../tasks/lab/pendulum_dock.py) models a 16 g shell around a fixed 74 g insert. In the first pair, the insert centres are 68 and 16 mm below the pivot. The visible geometry, load mass and target are identical. Contact forces drive the carriage and gravity acts on the displaced centre of mass.

| During transport | After release |
| --- | --- |
| ![Panda gripping the carriage as the hanging bar swings to the right](trials/pendulum/cycles-0-peak-top.png) | ![Open hand withdrawn above the stationary carriage](trials/pendulum/cycles-0-release-side.png) |

These review frames come from the finer integration replay. The actual decision images [after the probe on seed 0](trials/pendulum-cycles-001/pendulum-dock-0000/observation-3-1.png) and [seed 1](trials/pendulum-cycles-001/pendulum-dock-0001/observation-3-1.png) show different responses to the same 12 mm stroke. In the first case, the fixed controller travels past the mark and reverses. In the second it brakes short and advances.

### Can a direct joint policy adapt?

| Level 3 condition | Episodes | Pairs |
| --- | --- | --- |
| [Two motion profiles, MuJoCo, seeds 0–7](trials/pendulum-001/) | 3/8 | 1/4 |
| [Adaptive timing and reversal distance, same seeds](trials/pendulum-adaptive-001/) | 8/8 | 4/4 |
| [Adaptive timing, additional MuJoCo seeds 8–23](trials/pendulum-transfer-001/) | 16/16 | 8/8 |
| [Deliberately inverted profile choice, seeds 0–1](trials/pendulum-inverted-001/) | 0/2 | 0/1 |
| [Two profiles, full Cycles sensor loop, seeds 0–1](trials/pendulum-cycles-001/) | 2/2 | 1/1 |
| [Adaptive timing, full Cycles sensor loop, seeds 0–1](trials/pendulum-adaptive-cycles-001/) | 1/2 | 0/1 |
| [Two profiles, first-contact timer and coarse loads, seeds 32–33](trials/pendulum-contact-001/) | 2/2 | 1/1 |
| [Adaptive timing, first-contact timer and coarse loads, same seeds](trials/pendulum-adaptive-contact-001/) | 1/2 | 0/1 |
| [Astra, direct Panda joints, first-contact timer, MuJoCo, seeds 32–33](trials/pendulum-astra-001/) | 0/2 | 0/1 |
| [Astra, same task and sensors, path-traced Cycles images](trials/pendulum-astra-cycles-001/) | 0/2 | 0/1 |

**Astra reached the mark twice and failed both holds.** With no supplied joint targets, Astra issued six commands on seed 32 and nine on seed 33. It opened the fingers, withdrew and chose to stop in each trial. The cart finished just 0.026 and 1.460 mm from the target. The bar was still swinging at 9.96° and 20.88° from vertical, outside the ±1° tolerance. [Replaying those commands at 0.25 ms](trials/pendulum-astra-001/fine.json) reproduced both failures. The model received 30 verified camera images across 15 requests. This pair distinguishes accurate placement from swing suppression on these two trials.

Both controllers use the same offline joint calibration. The adaptive fit depends on the marker’s apparent position and the difference between fingertip loads. Rounding two readings can change its choice of braking motion. The first eight seeds are development cases. A separate [privileged trajectory search](trials/pendulum/witness.json) established that all eight were solvable with the full evaluator at both 0.5 and 0.25 ms. All motor commands in these trials replayed. Each camera file was checked against its logged digest before archiving selected frames.

Seeds 8–23 contain 15 distinct combinations of target position and core depth. The adaptive controller solved all 16 episodes under the original camera calibration. Its success was fragile. On the first eight episodes, [shifting the probe image](trials/pendulum/offsets.json) one pixel horizontally in either direction reduced success from **8/8 to 2/8**. We first reconstructed the original commands exactly from the recorded side frames and pad readings. Only the horizontal image registration changed in the two interventions. The cameras are fixed, and the marker crop stays well inside the image. With Cycles on seed 0, the cart stopped within 0.28 mm of the target but the bar was still 4.26° from vertical.

```bash
python -m tools.check_dock_transfer docs/research/trials/pendulum-adaptive-001 --out runs/offsets.json
```

### When a still image looks solved

| Seed 32 at the final decision | Seed 33 at the final decision |
| --- | --- |
| ![The tip passes through the target at high angular speed](trials/pendulum-astra-cycles-001/pendulum-dock-0032/observation-9-1.png) | ![The tip rests just outside the permitted angle](trials/pendulum-astra-cycles-001/pendulum-dock-0033/observation-4-1.png) |

These are two of 28 verified RGB exposures sent to Astra through 14 model calls. On seed 32 the cart finished at 84.998 mm against an 85 mm goal. The bar was within 0.731° of vertical but moving at 3.790 rad/s, over 18 times the limit. On 33 it stopped at 85.008 mm with an angular speed of 0.156 rad/s and an angle of −2.028°. Both missed the continuous hold. [Replaying the motor commands at 0.25 ms](trials/pendulum-astra-cycles-001/fine.json) confirmed both misses. We cannot infer a renderer effect from two stochastic runs.

The new [paired exposure option](../../tasks/lab/#measuring-swing-from-two-exposures) adds the previous 40 ms of side-view motion. For this illustration we reconstructed that earlier image **after** the original Astra run. The two current images reproduced the transmitted PNGs byte for byte. The [timing check](trials/pendulum/exposure/proof.json) verified the original commands, camera poses and physical outcomes.

| Load | Reconstructed 40 ms earlier | Current image sent to Astra |
| --- | --- | --- |
| 32 | ![Early bar tilted to the left](trials/pendulum/exposure/32-earlier.png) | ![Bar crossing the target](trials/pendulum-astra-cycles-001/pendulum-dock-0032/observation-9-1.png) |
| 33 | ![Bar near its turning point](trials/pendulum/exposure/33-earlier.png) | ![Bar after reversing](trials/pendulum-astra-cycles-001/pendulum-dock-0033/observation-4-1.png) |

On seed 32 the angle changed from +7.745° to −0.731° in the 40 ms interval. On seed 33 the motion reversed between exposures. Two images convey average motion and can still give the wrong instantaneous direction near a reversal.

The [motion controller](../../examples/pendulum_motion.py) measures horizontal marker displacement over the two exposures. A constant lateral camera shift cancels in this difference. For the long-period loads it rounds the estimated insert depth to this fixture's 1 mm spacing. For short periods it uses another image of the marker relative to the teal target during braking. It reads no pad loads.

In [development replays](trials/pendulum/motion.json), these commands solved 16/16 MuJoCo cases on seeds 0–7 and 32–39, which repeat the same eight mechanisms, and 7/8 Cycles cases on seeds 0–7. These were calibration images followed by command replay. On seed 4 the measured displacement was 6.720 px with MuJoCo and 6.635 px with Cycles. That difference shifted the estimate from 65 to 66 mm and the final pulse from 120 to 130 ms. We retained the original fit and its misses.

As a control, the [earlier visual policy](trials/pendulum-motion-cycles-001/) received paired Cycles exposures on 64–65 and ignored the historical image. It held 65 for 375.5 ms and missed 64. Both runs replayed and the hashes of all 37 transmitted frames matched the saved files.

The [motion controller in the Cycles loop](trials/pendulum-velocity-cycles-001/) held both 64 and 65 for 375.5 ms. On the [full displaced-camera set in MuJoCo](trials/pendulum-velocity-001/) it solved 20/32 episodes and 7/16 complete pairs. The earlier visual controller reached 26/32 and 10/16 over those mechanisms using only the current frame at each decision. Measuring motion alone did not reliably improve transfer across camera placements. We verified all 614 images in the two motion-controller runs and replayed all 34 trajectories.

With the same 40 ms interval on the fixed cameras, [Astra](trials/pendulum-astra-motion-001/) failed both episodes. On 32 it exceeded the hand load limit on the fifth command. The simulator reported a peak of 289.85 N at 0.5 ms and 268.03 N at 0.25 ms. On 33 it stopped with the cart 0.222 mm past the goal and 3.562° of swing. [The finer replay](trials/pendulum-astra-motion-001/fine.json) reproduced both failures. The difference in peak force warrants caution about exact impact loads.

### Can a controller tolerate remounting its cameras?

We moved each camera mount independently in three dimensions on seeds 64–95. The [geometric check](trials/pendulum/mounts/summary.json) found a maximum horizontal side-view target shift of 3.503 pixels. The tip stripe stayed in frame in 400 sampled poses. Across 16 pairs, [MuJoCo reset RGB](trials/pendulum/mounts/mujoco.json) and the geometry supplied to Cycles matched between twins. We checked [rendered Cycles resets](trials/pendulum/mounts/cycles.json) on one pair, 64 and 65. The tight crop and unusually clean surfaces remain limitations.

The adaptive controller solved [18 of 24 contact-timed episodes](trials/pendulum-contact-base-001/) at the original camera positions. With unchanged dynamics and the same coarse loads, it solved [5 of the same 24 after remounting](trials/pendulum-shift-base-001/).

The [registered controller](../../examples/pendulum_registered.py) estimates lateral and vertical displacement and magnification from the printed ruler. It then applies the same calibrated braking rule to the corrected side image. The visual variant reads the marker again near the end of the short-period transport and adjusts the final pulse without pad feedback.

| Displaced camera condition | Episodes held | Both loads held |
| --- | --- | --- |
| [Original controller, seeds 64–87](trials/pendulum-shift-base-001/) | 5/24 | 0/12 |
| [Registration only, same seeds](trials/pendulum-shift-reg-001/) | 18/24 | 6/12 |
| [Visual braking, same seeds](trials/pendulum-shift-visual-001/) | 21/24 | 9/12 |
| [Visual braking, additional seeds 88–95](trials/pendulum-final-visual-001/) | 5/8 | 1/4 |
| [Registration only, Cycles, seeds 64–65](trials/pendulum-shift-cycles-001/) | 0/2 | 0/1 |

All commands replayed. The first eight mechanisms were used during controller development. The [controlled exchanges](trials/pendulum-shift-reg-001/sensing.json) keep the first three commands fixed and use the exact images and rounded loads delivered to the controller. Replacing just the probe photo with its twin's changed all 24 braking decisions and gave **0/24** holds. Exchanging only the rounded pad readings changed no commands. Halving the integration step preserved all 24 registered verdicts. This establishes reliance on the photo in this controller. It says little about an unfamiliar rig. The [Cycles transfers](trials/pendulum-shift-cycles-001/sensing.json) missed with residual angles of −2.91° and 3.74°.

```bash
python -m tools.check_dock_sensing docs/research/trials/pendulum-shift-reg-001 --out runs/sensing.json
```

With [paired Cycles exposures](trials/pendulum-astra-motion-cycles-001/) Astra reached the 85 mm target to within 0.148 and 0.658 mm. It stopped with residual angles of −8.440° and +4.602°. Both trials failed. On 33 the bar reached 72.33° during transport and was moving at −8.369 rad/s at the end. [The same motor histories at 0.25 ms](trials/pendulum-astra-motion-cycles-001/fine.json) still failed. All 58 exposures across 20 calls matched the logged hashes. Supplying the extra frame was insufficient in these trials.

### How sensitive is braking to camera noise?

| Clean frame sent after the probe | Same motion with the dim sensor |
| --- | --- |
| ![Carriage and marker after the third stroke](trials/pendulum-velocity-001/pendulum-dock-0064/observation-3-1.png) | ![The same marker and scale with simulated sensor noise](trials/pendulum-sensor-dim-001/pendulum-dock-0064/observation-3-1.png) |

With [noise inside the observation loop](trials/pendulum-sensor-dim-001/), the motion controller solved 3/8 episodes on 64–71, down from 7/8 in clean RGB. Each image digest matched its log, including all 151 exposures in the dim run. The controller received each image after noise was applied. Both loads saw identical reset pixels. This is one noise draw per mechanism.

In a separate [sensitivity study](trials/pendulum/noise.json), we varied the archived probe and braking images and replayed the resulting motor commands from reset. Both controllers solved 23/24 trials on the bright setting. On the dim setting the motion controller solved 10/24 and the ruler-based visual controller solved 20/24. The 24 trials reuse eight scenes with three draws each. Mean absolute change in the short-period braking estimate was 1.898 mm and 0.053 mm respectively. The two policies also use different marker measurements. The experiment does not isolate a single cause or estimate camera performance on hardware.

```bash
reasoning-bench run --task pendulum-dock --interface servo --level 3 --camera-only \
  --motion-pair --camera-noise dim --noise-seed 157 --seeds 64 65 66 67 68 69 70 71 \
  --policy examples/pendulum_motion.py:Policy --save-frames --out runs/dim
```

### Can the first probe be inconclusive?

The [concealed damper](../../tasks/lab/#concealed-rotary-damper) shares the same 66.45 mm insert position across both cases. The 260 g cart includes a 6 g internal rotor. A two-sided MuJoCo tendon limit couples the two hinge angles after 8.5° of free play. The two rotor damping coefficients are 0.00016 and 0.0016 N m s/rad. These are synthetic test values.

| Lower damping after the fourth command | Higher damping after the same motion |
| --- | --- |
| ![Red marker 50.96 pixels from the cart](trials/pendulum-damper-001/pendulum-dock-0096/observation-4-1.png) | ![Red marker 42.84 pixels from the cart](trials/pendulum-damper-001/pendulum-dock-0097/observation-4-1.png) |

Both cameras matched at reset and after each of the first three commands. The [seven-command controller](trials/pendulum-damper-001/) then moved the cart toward −10 mm in 380 ms. The two images above led it to use different approaches to the final mark. It held both cases for 375.5 ms. At 0.5 and 0.25 ms integration, the matching commands passed all four trials and the [exchanged finishes](trials/pendulum-damper-001/crossed.json) missed all four.

The [Cycles policy run](trials/pendulum-damper-cycles-002/) held both loads. The two measured separations were [50.94 px](trials/pendulum-damper-cycles-002/pendulum-dock-0096/observation-4-1.png) and [42.66 px](trials/pendulum-damper-cycles-002/pendulum-dock-0097/observation-4-1.png). An initial renderer attempt stopped before inference because the cable exporter expected a material on a fixed joint coupling. The exporter now skips tendons without a spatial path.

### Can a fixed trajectory bypass the damper?

**Yes, on both deadlines.** The [first blind control](trials/pendulum-damper-blind-001/) prepositions the jaws with 0.5 mm clearance, then closes during a 1,500 ms transfer. The bar peaks at 5.28°, below the 8.5° of free travel. Both loads passed at both integration steps, with [at least 20 ms remaining](trials/pendulum-damper-blind-001/margins.json).

Seeds 98–99 preserve the mechanism and shorten the level 3 deadline from 1,950 to 1,720 ms. A [retimed glide](trials/pendulum-fast-glide-001/) exhausted the clock on both, while the [seven-command visual policy](trials/pendulum-fast-001/) held both after a shorter withdrawal. A further search found a [four-command solution without observations](trials/pendulum-fast-correction-001/). It drives 1 mm past the goal and sweeps back 7.5 mm during withdrawal. The bar peaks at 6.97° and the rotor remains idle. The smallest [margins](trials/pendulum-fast-correction-001/margins.json) across both integrations were 7.25 ms of time and 0.060° of angle. These controls are calibrated on the same pair. A tight deadline can test precise braking while leaving the hidden resistance irrelevant to a successful strategy.

On that same short deadline [Astra with paired side views](trials/pendulum-fast-astra-001/) stopped both attempts. It placed the cart within 0.22 mm of the target both times. Residual angles were 2.005° and 11.693° against a 1° limit. Neither trial registered any stable hold. Both trajectories replayed, and all 37 camera files matched the 13 request records.

### A shortcut before the timer starts

The [independent physics review](trials/pendulum/physics.json) found that submillimetre movements could excite the bar without leaving the initial 0.5 mm window. The same probe put the two red tips about 5.88 mm apart. A privileged controller could wait 15 seconds for motion to decay and still finish. Both inertia assignments passed at both timesteps. Starting the clock at the first contact above 0.1 N stopped all four delayed attempts. The original six-command reference still completed in 1.906 and 1.816 seconds at the nominal step.

This task allows sensing through contact. The initial squeeze itself can change pad readings, arm feedback and a few pixels. A deliberate 12 mm motion gives a stronger visual signal, but a successful run alone cannot establish that the agent used it. At a 2° release the native rail produced periods of about 524 and 376 ms, close to the small-angle calculation for the model. The same [audit](trials/pendulum/physics.json) checks inertia, recoil, clearance, end stops, hold and an additional second after release.

The [camera audit](trials/pendulum/metrics.json) and [sightline check](trials/pendulum/sweep.json) found an unobstructed view along both tested trajectories. One degree of swing displaces the marker centre by about 1.44 pixels in the front view. Rail drag, bearing loss, grip compliance and camera response still need measurements on a real fixture.

```bash
python -m tools.check_pendulum --out runs/pendulum-physics.json
python -m tools.plan_pendulum --seeds 0 1 2 3 4 5 6 7 --out runs/pendulum-witness.json
```

## Moving Catch

[The Panda lifts the stop that restrains a carriage](../../tasks/lab/#moving-catch). The same stop becomes the cargo. A spring pulls the empty 400 g carriage along one axis. A separate 80 g slider with viscous damping makes contact after 6 mm of travel. From seed 48 a second 80 g slider engages at X = −10 mm. Its drag is hidden. There is no timer switching velocities and no attachment between the fingers and the 216 g stop.

The evaluator observes the motion at 0.5 ms intervals. It checks the full projected brass foot at the downward rim crossing, contact with the 3 mm liner by X = 114 mm, then the signed support force, orientation and relative velocity throughout a 250 ms ride with the hand withdrawn. Touching a moving rail component with the hand, or holding the cargo against the moving carriage after disengagement, ends an episode. Motion pauses during inference. Each command adds 300 ms of simulated settling.

### Can a fixed sequence solve both episodes?

Yes on one early pair. An independent physics reviewer found an [eight-command blind drop](trials/catch-checks/blind-20-21-before.json) at X = −40 mm that passed seeds 20 and 21 at both integration steps. At the moment the foot entered, the two cup positions differed by less than their combined clearance. Seeds 24–47 repeat the original dynamics with a two-rib guard over the start and an opening gate at X = −15 mm. [Replaying the shortcut on 44 and 45](trials/catch-checks/blind-20-21-guarded-comparison.json) left all 2.119 N on the guard at both steps. A [public camera controller](trials/catch-public-001/) still solved both.

### When does the image become useful?

On the staged rig the reference lift ends at X = −15.53 mm for both cups, before the second slider engages. The [scripted controller](../../examples/moving_catch.py) holds its last joint targets for another 600 ms plus settling and estimates the displacement in the front camera. The two higher views below show what changed during that interval on the transfer pair.

| Seed 64 after the hold | Seed 65 after the same hold |
| --- | --- |
| ![Fast carriage after second contact](../../tasks/lab/gallery/moving-catch/64-6-top.png) | ![Carriage slowed by the second slider](../../tasks/lab/gallery/moving-catch/65-6-top.png) |

The initial vertical camera hid the carriage behind the wrist. The revised 45° camera exposes the white center marks. The primary images for 64 and 65 matched byte for byte through the lift. The stripes then separated by about 14 pixels. Position estimates from ten rendered frames differed from the corresponding simulation poses by at most 0.19 mm. This measures readability within the renderer. Seeds below 100 use an idealized joint spring. Liner compression and damping have no hardware calibration.

The intervention swaps only the latest front image between twins. Everything else visible to the controller stays fixed. On the staged cases, the first two images remain unchanged. The table gives level 3 episodes solved at 0.5 ms. Replaying the same commands at 0.25 ms reproduced every verdict.

| Camera and seeds | Matched | Latest frame swapped | Comparison |
| --- | --- | --- | --- |
| [MuJoCo 0–7](trials/catch-checks/mujoco.jsonl) | 8/8 | 0/8 | Aiming at the current position solved 0/8 |
| [Cycles 0–3](trials/catch-checks/cycles.jsonl) | 4/4 | 0/4 | Current position solved 0/4 |
| [Cycles 44–45](trials/catch-checks/guarded-cycles.jsonl) | 2/2 | 0/2 | Current position solved 0/2 |
| [MuJoCo 48–55](trials/catch-checks/staged-mujoco.jsonl) | 8/8 | 0/8 | Doubling the post-lift X and adding 80 mm solved 4/8 |
| [Cycles 48–49](trials/catch-checks/staged-cycles.jsonl) | 2/2 | 0/2 | The same rule solved 1/2 |
| [MuJoCo 64–67](trials/catch-checks/transfer-mujoco.jsonl) | 4/4 | 0/4 | The same rule solved 1/4 |

A difficulty reviewer found that [one threshold on the latest image](trials/catch-checks/bins-staged.jsonl) was enough to score 8/8 on 48–55. The policy simply selects a target of 34 or 74 mm. Seeds 64–67 introduce intermediate drag and move the opening gate from +20 to +28 mm. [The same two targets](trials/catch-checks/bins-transfer.jsonl) solved just 2/4, with zero complete pairs. These results establish dependence on a fresh image for this controller. A more flexible mapping from a single late frame could still succeed.

On the next eight pairs, seeds 68–83, [the same controller](trials/catch-checks/variable-mujoco.jsonl) solved 16/16 with the correct image and 0/16 with the swapped image at both resolutions. Doubling X after lifting solved 4/16. [The two-target policy](trials/catch-checks/variable-bins.jsonl) solved 8/16. Neither shortcut solved both members of any pair.

A stronger [single-frame policy](../../examples/catch_history.py) solved [all 16 episodes at both steps](trials/catch-history/affine.jsonl). It estimates the blue face center once after the hold. A straight line fitted to the earlier targets on 48–55 maps that one pixel coordinate to a drop position. The smallest entry margin was 6.71 mm. This exposed a shortcut in the observation schedule.

### When two speeds look identical

The new pairs vary drag both before and after the second shoe engages. Compare two reference runs with the same commands through pickup and a 600 ms hold followed by the standard 300 ms settling time.

| Seed 100 after lifting | Seed 101 after lifting | Both seeds after the hold |
| --- | --- | --- |
| ![Cup farther left on the first run](../../tasks/lab/gallery/moving-catch/100-5-top.png) | ![Cup farther right on the second run](../../tasks/lab/gallery/moving-catch/101-5-top.png) | ![Both marks aligned at X of 8 mm](../../tasks/lab/gallery/moving-catch/100-6-top.png) |

At the end of the hold all three Cycles images match byte for byte. The unrounded carriage positions are 8.005 and 8.042 mm. The speeds are 32.20 and 19.67 mm/s. All three sliders are rendered at 0.1 mm resolution on every frame, synchronized to the body transforms used by the position readout. The simulator retains its full precision. This is a designed observation ambiguity. It has not been validated with a physical camera.

The [motion estimator](../../examples/catch_history.py) estimates drag from the front images at pickup and after the hold. Swapping one exposure keeps the other images, joint commands up to the hold and nonvisual inputs fixed. Seeds 100 and 101 match at the hold. Seeds 100 and 102 match at the lift, as do 101 and 103. The additional four pairs on seeds 104–111 match at the hold. The results below held at both 0.5 and 0.25 ms integration steps with fixed motor replays.

| Input and seeds | Correct frames | Only lift swapped | Only hold swapped |
| --- | --- | --- | --- |
| [MuJoCo 100–111](trials/catch-history/mujoco.jsonl) | 12/12 | 0/10 | 0/4 |
| [Cycles 100–103](trials/catch-history/cycles.jsonl) | 4/4 | 0/2 | 0/4 |

The two interventions use different subsets because only one exposure may change. The swaps reproduced the other trajectory's command hash. These controls demonstrate temporal dependence for the scripted estimator at these observation times. An unrestricted agent can change its timing or take another look. The model harness supplies its previous side and front views on every decision after the first on seeds 100–111.

The [public CLI policy](trials/catch-history-public-001/) also solved 100 and 101 in nine commands each. Its front PNGs matched the controlled Cycles experiment at both exposures. All three views differed at pickup and matched byte for byte after the hold. [Moving the same motor commands to the other carriage](trials/catch-history-public-001/cross-replay.json) failed in both directions at both integration steps.

### Does the carriage actually need different releases?

Starting at seed 100, two MuJoCo spatial tendons pull the carriage through fixed guides under the end caps. Each contributes 0.425 N/m. The original slide spring is disabled. The Cycles camera constructs its cables from the simulated wrap points. The shoes and deck collide, while the cable paths themselves have no collision volume. The guides approximate a return bend with fixed points. They do not model bearing losses, cable wear or a deforming pulley.

The [rail audit](trials/catch-history/rails.json) found no carriage actuator force. Summed spring force agreed with the analytical force to within 3 × 10⁻¹⁵ N. All 24 level 3 reference runs passed across the two steps. The worst simulated penetration was 1.10 mm. Agreement with the force law checks the implementation, while hardware agreement remains unmeasured.

For each trial the audit repeats the same first six commands and keeps the payload suspended. Every unloaded carriage passed the deadline. Among the first four cases, the closest centers were **17.031 mm apart** during simultaneous legal entry. A 32 mm upright foot fits the 48 mm opening with 8 mm on either side. The two acceptance intervals therefore do not overlap at the tested times. This argument assumes the same release schedule and an undisturbed carriage up to entry. Wider levels have different clearances.

```bash
python -m tools.check_moving_catch --start 68 --pairs 8 --affine --out runs/catch-affine.jsonl
python -m tools.check_moving_catch --start 100 --pairs 6 --out runs/catch-history.jsonl
python -m tools.check_moving_catch --start 100 --pairs 2 --renderer cycles --out runs/catch-history-cycles.jsonl
python -m tools.check_catch_rails --out runs/catch-rails.json
```

### Astra trials

All trials used Cycles, finger feedback and no numeric object positions. On seeds 0 and 1, [Astra with the joint grid](trials/catch-joints-001/) solved 2/2. [Direct servo](trials/catch-servo-001/) solved 1/2. On the faster episode the foot landed at X = 88.75 mm, then the moving handle hit the right finger during withdrawal. [That failure repeated at the finer step](trials/catch-servo-001/cross-replay.json).

On [staged seeds 48 and 49](trials/catch-staged-joints-001/), Astra with the grid succeeded in 9 and 11 commands. [Matched replays](trials/catch-staged-joints-001/cross-replay.json) passed at both steps. Swapping the dynamics yielded no successes. That comparison tests motor trajectories. It does not isolate which images the model used.

[Astra with direct joint control](trials/catch-transfer-servo-001/) also solved both transfer seeds 64 and 65 without IK candidates. The faster carriage received the foot at X = 75.958 mm after 8 commands and the slower one at X = 96.932 mm after 11. Withdrawal took one further command each. [Both physical replays passed at both steps](trials/catch-transfer-servo-001/cross-replay.json). Neither trajectory worked on its opposite twin.

[Astra with the grid on 100 and 101](trials/catch-history-joints-001/) solved both in 9 and 10 commands. It chose different timings and landed at X = 59.886 and 59.384 mm. Its camera observations therefore differ from the controlled image comparisons above. [Neither motor trajectory transferred to the opposite dynamics](trials/catch-history-joints-001/cross-replay.json).

[Astra with direct joint control on 100 and 101](trials/catch-history-servo-001/) also solved both in 9 and 10 commands, without IK candidates. The landings were at X = 65.251 and 66.268 mm. Each decision after the first included the previous side and front PNGs, verified by hash. [Only matched motor replays succeeded](trials/catch-history-servo-001/cross-replay.json) at both integration steps. Since Astra chose its own timing, these successes alone cannot establish that it used the earlier images.

[The second direct pair](trials/catch-history-servo-002/) on 102 and 103 succeeded in 10 and 9 commands. [Matched replays](trials/catch-history-servo-002/cross-replay.json) moved the landing by less than 0.03 mm when the integration step halved. Neither swapped trajectory landed. Four successes in four live trials leave the unrestricted task too easy to distinguish stronger controllers on these seeds.

```bash
python -m tools.check_moving_catch --start 48 --pairs 4 --out runs/catch-staged.jsonl
python -m tools.check_moving_catch --start 64 --pairs 2 --out runs/catch-transfer.jsonl
python -m tools.check_moving_catch --start 64 --pairs 2 --bins --out runs/catch-bins.jsonl
python -m tools.check_moving_catch --start 68 --pairs 8 --out runs/catch-variable.jsonl
python -m tools.check_moving_catch --start 68 --pairs 8 --bins --out runs/catch-variable-bins.jsonl
python tools/check_socket_transfer.py docs/research/trials/catch-servo-001 --out runs/catch-replay.json
```

### The timed chute

The [next rig](../../tasks/lab/#timed-chute) puts the same four drag conditions under a slotted lid at X = 74 mm. Level 3 narrows the moving opening from 48 to 40 mm. The upright foot has 2 mm of lateral clearance in the fixed port and 4 mm in the cup. The opening time now matters even when the arm has positioned the payload perfectly. The nominal cup speeds at entry range from 12.75 to 30.15 mm/s. At a fixed, perfectly centered release this corresponds to roughly 130–310 ms of timing tolerance on either side. The actual grader checks pose, speed, contact, support and withdrawal throughout the motion.

On [128 and 129](trials/catch-chute-servo-001/) Astra controlled the seven joints and gripper directly with Cycles cameras. It solved 128 in 11 commands. On 129 the foot hit the lid on command 10. Its center was offset 1.775 mm along Y and its tilt was 1.66°. The projected foot grazed the lip even though the cup was at X = 75.75 mm. [Both outcomes repeated at the finer step](trials/catch-chute-servo-001/cross-replay.json). This scored **1/2 episodes and 0/1 pairs**. A limit on when the robot can take pictures does not prevent it from moving or sensing finger forces.

An independent difficulty reviewer found a shortcut. Holding for 400 ms instead of 600 ms separated the four positions in one image. A lookup fitted to the leftmost blue pixels solved every case. The [shortcut check](trials/catch-chute/shortcut.json) reads the public joint grid at reset and only one front image after six commands. These are calibration results on four known settings.

| Sampling protocol | Distinct images at decision | Lookup successes |
| --- | --- | --- |
| 128–131, pictures on demand until 2.30 s | 4 | 4/4 |
| 144–147, fixed exposures at 1.240 and 2.140 s | 2 | 1/4 |
| Same 144–147 scenes with free sampling restored | 4 | 4/4 |

The last comparison holds the higher-contrast scales, camera geometry and dynamics fixed. At the lookup decision 1.940 s had elapsed. The last exposure was 700 ms old. The simulator captures poses inside motor commands and timestamps the resulting views. No new render is made between exposures, so lighting and reflections cannot reveal later motion. Sampling is triggered by stop displacement. Different pickup motions can still change the relationship between trigger and actual release.

[Astra on the fixed schedule](trials/catch-burst-servo-001/) solved 144 in eight direct joint commands, landing at X = 73.43 mm. It received the two exposures at 1.3935 and 2.2435 s after trigger. The next request repeated the same images. On 145 it overloaded the hand on the second command before pickup. [Both outcomes reproduced at 0.25 ms](trials/catch-burst-servo-001/cross-replay.json). This is another 1/2 episodes and 0/1 pairs. The second episode provides no evidence about the model's ability to estimate time.

The [overload diagnostic](trials/catch-chute/overload-145.json) found that the left pad struck the loading guard at all four integration steps. At 0.5 ms the right pad hit the chute in the same step. The controller aborted immediately. The standard log rounds this sub-millisecond contact to zero milliseconds. The trace below retains fractional durations. Changing the pad relaxation time from 4 to 12 ms reduced the reported peak from 1,370 to 445 N at 0.5 ms. Even a slower descent still hit the guard. Interpret the collision as a failed approach. The reported peak is sensitive to modeled compliance and sampling, and has no hardware calibration.

The [public controller](../../examples/catch_history.py) estimates the two drag rates and predicts time to the port. It bases the estimate on the trailing edge when the lid hides the leading edge. The table shows level 3 at 0.5 ms. Replaying all motor sequences at 0.25 ms preserved every outcome.

| Camera and conditions | Matched | Only lift swapped | Only hold swapped |
| --- | --- | --- | --- |
| [MuJoCo 128–131](trials/catch-chute/mujoco.jsonl) | 4/4 | 0/2 | 0/4 |
| [Cycles 128–131](trials/catch-chute/cycles.jsonl) | 4/4 | 0/2 | 0/4 |
| [MuJoCo 144–147](trials/catch-chute/fixed-mujoco.jsonl) | 4/4 | 0/2 | 0/4 |
| [Cycles 144–147](trials/catch-chute/fixed-cycles.jsonl) | 4/4 | 0/2 | 0/4 |

Each swap changes one image while holding the other image and public nonvisual inputs fixed. The resulting command hash matched the source case. The experiment demonstrates dependence on both frames for this controller. It does not show generalization to unseen drag values or establish how a language model made a decision.

The [public CLI policy on 144 and 145](trials/catch-burst-public-001/) caught both loads. Its two front images on each seed matched the controlled Cycles comparison by hash. All three images were repeated verbatim after command 6. [Neither trajectory transferred](trials/catch-burst-public-001/cross-replay.json) to the opposite carriage.

[Astra completed both remaining fixed-schedule trials](trials/catch-burst-servo-002/) with direct joint commands. At entry the cup was moving at 12.79 mm/s on 146 and 30.11 mm/s on 147. Each trial took seven decisions and nine commands. [Swapping the trajectories](trials/catch-burst-servo-002/cross-replay.json) caused one late catch and one early catch at both integration steps. Across all four fixed-schedule trials, Astra solved **3/4 episodes and 1/2 pairs**. The pre-pickup collision on 145 counts as a failure.

**Separate pickup diagnostic.** With `--start-grasped`, we replayed the first three joint commands from 144 on both 144 and 145. The actor inherited the actual pose, command history and finger loads, with 12 commands remaining. [Astra then solved both](trials/catch-grasp-servo-001/) using direct joint control. [Exchanging those commands](trials/catch-grasp-servo-001/cross-replay.json) between brake settings failed at both steps. The new trial demonstrates a successful lift, timed release and withdrawal on 145 from an established grip. It leaves the original failure and the full-episode score unchanged.

The visual reviewer found that grazing light washed out the 0.6 mm scale markings. The fixed-exposure rig uses 1.5 mm ivory ticks on a dark strip and highlights the split lip. In the 512 px overhead view the near ticks span about 1.8 pixels, up from 0.72. The last 210 mm tick is just outside its backing. The uniform worktop and shroud still need comparison to a real rig.

One full-suite run failed the earlier MuJoCo image equality check on seeds 100 and 101. Six independent repeats gave identical held images with zero differing pixels. A second full run passed. The cause remains open. The comparison still requires byte equality and now reports pixel counts and peak channel differences on failure.

```bash
python tools/check_chute_shortcut.py --out runs/shortcut.json
python -m tools.check_pad_impact --out runs/overload.json
python -m tools.check_moving_catch --start 128 --pairs 2 --out runs/chute.jsonl
python -m tools.check_moving_catch --start 144 --pairs 2 --renderer cycles --out runs/fixed.jsonl
python tools/check_socket_transfer.py docs/research/trials/catch-chute-servo-001 --out runs/chute-contact.json
```

### Where is the opening?

The [variable rig](../../tasks/lab/#variable-opening) combines two problems. A robot must locate a 36 mm square opening on the lid, then hit a moving 40 mm cup under it. A centered 32 mm foot clears the lid by 2 mm on each side. Both the aperture and the alignment marks move between trials. The cover has separate metal panels, fasteners and feet. These exterior details affect the policy cameras only. The actual aperture, rails, chute walls and moving cup participate in contact.

Seeds 160–223 form 16 groups of four. Each group samples initial drag, two final drag values and two opening positions. Flipping the low bit of the seed changes only the final drag. Flipping the next bit moves only the opening and attached hardware. The policy receives the same instructions and proprioception at reset. It gets no numerical value for the exact opening or either drag coefficient. The two exposures after lift stay fixed at 1.240 and 2.140 seconds.

The [public controller](../../examples/port_catch.py) uses a joint grid for motion. It projects two center marks from the reset image onto the known lid plane and fits a damped spring model to the cup stripe in two front images. It uses a calibrated camera, known rig dimensions and an approximate release delay. Its largest opening measurement error was 0.048 mm or less on these clean simulated frames. Sensor noise and calibration drift could dominate that error in a real camera.

| Level 3 | Correct images | Swap the overhead reset image only | Swap both front motion images only |
| --- | --- | --- | --- |
| [MuJoCo 184–199](trials/catch-port/held-out.jsonl) | 16/16 | 0/16 | 0/16 |
| [Cycles 160–163](trials/catch-port/cycles.jsonl) | 4/4 | 0/4 | 0/4 |

The [comparison](../../tools/check_port_transfer.py) checks for matching public requests before and after the same six commands. For the motion swaps, both reset images also match by hash. All 20 wrong opening images caused lid contact. With wrong motion images, ten drops were early, eight were late and two missed the cup. Every outcome repeated when replaying the commands at 0.25 ms instead of 0.5 ms. This identifies which pixels the **public controller** needs. It leaves open whether a model can find a shortcut with one exposure.

[Astra on 160 and 161](trials/catch-variable-servo-001/) controlled the seven Panda joints and gripper directly with Cycles cameras and no IK waypoints. Both trials had an 82 mm port. It solved both in nine commands each, with 0.935 and 2.667 mm of cup clearance at entry. [Neither action stream](trials/catch-variable-servo-001/cross-replay.json) worked on the other brake setting. The [public controller](trials/catch-variable-public-001/) also solved both through the CLI. This pair tests speed variation at one opening.

The [independent physics audit](trials/catch-port/physics.json) ran 64 private feasibility trajectories and replayed each at half the integration step. All 128 runs passed and carried the payload for an extra 250 ms. The greatest change in cup position at entry was 0.177 mm. Minimum projected port clearance was 1.903 mm. Simulated liner overlap reached 1.142 mm and peak deck load reached 89.24 N. These checks cover numerical stability of the reference. Contact compliance, lighting and real camera accuracy still need measurements on hardware.

```bash
python -m tools.check_port_transfer --start 184 --groups 4 --out runs/ports.jsonl
python -m tools.check_port_transfer --start 160 --groups 1 --renderer cycles --out runs/ports-cycles.jsonl
python tools/check_port_physics.py --out runs/port-physics.json
reasoning-bench replay docs/research/trials/catch-variable-servo-001
```

[Astra on the 69 mm opening](trials/catch-variable-servo-002/) solved 162 in ten commands with 3.264 mm of rim clearance. On 163 the gripped stop moved sideways against the carriage before clearing it. The trial ended on command five at 4.032 s. [Both outcomes repeated](trials/catch-variable-servo-002/cross-replay.json) at the finer step. Across 160–163 this gives **3/4 full episodes and 1/2 complete pairs**. The failed lift preceded the first exposure.

### How much does dry resistance change a catch?

The original carriage has viscous damping but no dry friction in the slide joints. The [stress variant](../../tasks/lab/#rail-resistance) adds 10 mN of dry resistance to the carriage and 2 mN per shoe, on top of the original drag. This is a hypothetical disturbance. The 14 mN total is about 0.25% of the moving assembly's weight. During forward motion it shifts the effective spring equilibrium by 16.47 mm.

The [independent audit](trials/catch-port/rail-resistance.json) selected the longest transfer and the highest entry speed from the original 64 runs. The checks below use identical numeric commands at 0.5 and 0.25 ms integration steps. Retiming changes only the duration of the seventh command.

| Condition | Original 183, dry 241 | Original 206, dry 242 |
| --- | --- | --- |
| Level track, original commands | 2/2 | 2/2 |
| Dry track, original commands | 0/2 | 0/2 |
| Dry track, adjusted transfer | 2/2 at 4,950 ms, up from 4,590 ms | 2/2 at 1,290 ms, up from 1,120 ms |
| Original track, 0.10° downhill | 2/2 | 0/2 |
| Original track, 0.10° uphill | 2/2 | 2/2 |

With dry resistance, the original trajectories missed by a center offset of 4.80–4.90 mm against a nominal 4 mm tolerance. The tilt test rotates gravity in the rig's frame after reset, preserving its magnitude. On 206 downhill, the rear shoe had already moved 6.61 mm before pickup. On 183 downhill the remaining clearance was as little as 0.051 mm. Every successful test included an additional 250 ms coast.

[All eight dry reference trajectories](trials/catch-port/resistance-physics.json) passed at both steps with at least 3.776 mm of rim clearance. The [public RGB controller](trials/catch-port/resistance-mujoco.jsonl) also solved 8/8 at both steps. Ignoring dry resistance while refitting viscous drag from the same images still solved 8/8. At 0.5 ms the worst clearance fell from 3.067 to 1.027 mm. Swapping the two motion photographs across the paired brake settings gave 0/8. These controls separate open-loop sensitivity from a controller's ability to adapt using observed motion. No hardware coast curve is available for calibration.

```bash
python tools/check_rail_resistance.py --out runs/rail-resistance.json
python tools/check_port_physics.py --resistance --out runs/dry-physics.json
python -m tools.check_port_transfer --start 240 --groups 2 --out runs/dry-rgb.jsonl
```

### When either photo alone is ambiguous

**OpenGL repeatability.** During a rerun the held frame on seed 101 differed from seed 100 by one red intensity unit at pixel (426, 289). The geometry and camera transforms matched. An [independent rendering check](trials/catch-history/gl-first-draw.json) found two values for the first unshadowed fill across 200 fresh contexts. Subsequent draws agreed. Moving Catch now discards the first unshadowed draw on the paired history tasks before capturing the policy image. The [warmed exposures](trials/catch-history/gl-warm.json) have different PNG hashes from the original observations. All 20 action hashes on seeds 100–103 matched their earlier values. The test still requires byte-for-byte equality between the matched images.

The [next eight cases](../../tasks/lab/#paired-exposures) test whether the controller combines exposures. For the standard six-command lift and hold, the first images on 224 and 226 match. The last images on 224 and 225 match. Each isolated exposure has a twin across all three cameras, although the two trials require different release times for this controller. The rig uses different physical brake settings to produce these coincidences at the existing 0.1 mm optical resolution. The simulator still integrates the unrounded state.

The [camera audit](../../tools/check_crossed_exposures.py) records the model's actual requests with a local recorder. It checks all three camera PNGs, the two previous images, prompts, sensor history, exposure times and the joint commands up to the drop decision. Each intervention replaces one exposure with a real observation from the paired rig, leaving the rest of the input identical. The public controller reads the overhead opening and front stripe without access to the true port or brake settings.

| Three-camera inputs | Both exposures | Substitute first only | Substitute last only |
| --- | --- | --- | --- |
| [MuJoCo 224–227, 84 mm opening](trials/catch-port/mujoco-224.jsonl) | 4/4 | 0/4 | 0/4 |
| [MuJoCo 228–231, 72 mm opening](trials/catch-port/mujoco-228.jsonl) | 4/4 | 0/4 | 0/4 |
| [Cycles 224–227, 84 mm opening](trials/catch-port/cycles-224.jsonl) | 4/4 | 0/4 | 0/4 |

Both integration steps gave the same outcomes. On 224 and 225, with identical last images, the controller took 2.26 and 3.37 seconds to transfer the stop in MuJoCo. This result applies to the public controller's fixed pickup. An agent choosing a different lift may change the observed trajectory. General claims about what all policies must remember would require controlling that choice too.

The [private physical check](trials/catch-port/crossed-physics.json) ran the same eight reference trajectories at both integration steps, with an extra 250 ms coast after scoring. All 16 passed. The largest change in cup position at entry was 0.156 mm. No exposure or camera reading participates in the grader's contact and carry checks.

[Astra with direct joint control](trials/catch-crossed-servo-001/) scored **1/2 episodes and 0/1 pairs**. On 225, the stop cleared the moving rim by 2.407 mm and the arm withdrew. On 224, the cup had already advanced to X = 88.498 mm when the stop reached the rim at X = 84.000 mm. The projected edge missed by 0.499 mm. Both outcomes repeated at half the integration step and [neither trajectory transferred](trials/catch-crossed-servo-001/cross-replay.json). Astra chose its own pickup on each attempt. Its last front views differed by hash, so these two attempts cannot establish dependence on the first exposure.

The [timing replay](trials/catch-port/misses.json) kept the seven joint targets and finger aperture of every command. With a 20 ms shorter approach on 224, the flange still clipped the rim by 0.024 mm. Shortening it by 30 ms instead let it enter with 0.213 mm to spare and land on the liner. Both results held at 0.25 ms. The recording ended before withdrawal, so the shorter approaches still earn zero credit. The same trace distinguishes the failure on 163. During lift the fingers still applied 30.93 N while the stop pressed on the carriage with 8.75 N. Its bottom was only 5.99 mm above the table.

```bash
python -m tools.check_crossed_exposures --start 224 --out runs/paired-images.jsonl
python -m tools.check_crossed_exposures --start 228 --out runs/paired-images-transfer.jsonl
python -m tools.check_crossed_exposures --start 224 --renderer cycles --out runs/paired-cycles.jsonl
python tools/check_port_physics.py --crossed --out runs/paired-physics.json
python tools/check_catch_misses.py --out runs/catch-misses.json
```

## Continuing experiments

The [local sensitivity worker](../../tools/continuous_lab.py) varies mass, sliding friction and bumper parameters. Each sample replays one fixed reference at two time steps. Track misses separately from invalid dynamics and step-sensitive outcomes. The ranges are engineering stress tests. Check `runs/continuous/physics-v2/summary.json` and the exclusive lock on its journal before resuming the same output directory. The worker honors a `STOP` file. A local batch runs for up to seven days and can resume its journal after interruption. It has no model or Git access.

In the [first 160 Blind Brake sensitivity samples](trials/brake-160.json), 122 held, 24 missed and 14 were sensitive to step size. Of those 14, twelve changed verdict between 0.5 and 0.25 ms. Two others shifted by more than 2 mm. All 14 flagged cases were replayed at 0.125 and 0.0625 ms after checking the original scene, commands and coarse results. **Four remain unresolved.** Samples 13 and 28 flipped verdict again. For 30 and 155, the two finest landings moved farther apart than the smaller margin to the scoring boundary. No conclusions about finer steps follow for the 146 cases outside this selection.

Recompute this prefix with `python -m tools.refine_brake --pairs 160 --out runs/brake-160.json`. To reuse a local journal, add `--journal runs/continuous/physics-v2/journal.jsonl`. This reads only completed rows and leaves the worker running.

The [200-sample extension](trials/brake-200.json) has 151 stable successes, 30 misses and 19 step-sensitive cases. Five new cases triggered refinement, including two verdict flips. All five retained their verdicts at the two finest steps and satisfied the landing stability check. The original four unresolved cases remain open. Use the same command with `--pairs 200` and a fresh output file.

[Sample 208](trials/refined-208.json) remains **invalid** despite a landing shift of just 0.0283 mm. At 8.910 s in the 0.5 ms run, MuJoCo reported 2.6002 mm of table penetration under the front amber puck and a 4.331 N normal force. Projecting the cylinder's half-height and radius onto the table normal at the contact pose gives only 0.001914 mm of overlap. An independent replay measured an upward velocity jump of 22 mm/s. At the three finer steps, the deepest contact was between the rear bumpers, below 0.41 mm. The new offline trace records both shapes, step time, force and an independent geometry check for plane–cylinder pairs. Reproduce with `python -m tools.continuous_lab --refine-index 208`. The original two journal runs reproduced exactly. The spurious impulse remains an open simulation issue.

The [first 240 samples](trials/brake-240.json) include 178 stable successes, 34 misses, 27 step-sensitive cases and the one invalid run above. Each perturbation family contributed 60 samples. All 27 step-sensitive cases and the invalid case were replayed at four steps. Of the 27, eighteen changed verdict on the first halving and two changed on the last. The four unresolved indices are still 13, 28, 30 and 155. The original 200-sample results reproduced exactly. The report keeps rejected physics in a separate section so a missing verdict cannot count as a score change.

The [280-sample audit](trials/brake-280.json) reproduced all earlier refinements. It found 204 stable successes, 40 misses, 35 step-sensitive cases and one invalid case. Eight new cases triggered refinement. In sample 242 the two finest landings moved 0.327 mm against a 0.039 mm margin. In 262 the verdict flipped from success to failure, with errors of 4.486 and 4.998 mm against a 4.5 mm radius. The four-step study now has **six unresolved cases**. The first four remain 13, 28, 30 and 155.

The [320-sample audit](trials/brake-320.json) spans 80 perturbations per family. It reproduces the previous refinements and brings the totals to 232 stable successes, 48 misses, 39 step-sensitive cases and one invalid run. Of the four new flags (287, 295, 310 and 311), 295 changed verdict on the first halving. All four passed the final stability check. Six earlier cases remain unresolved at four steps.

The [360-sample extension](trials/brake-360.json) reproduces the 320-sample prefix. It recorded 262 stable successes, 55 misses, 42 step-sensitive cases and one invalid run. Samples 348 and 351 changed from misses to holds on the first halving. Sample 349 missed at all four steps. Its first landing shifted by 2.245 mm. All three new flags passed the final stability check. Six earlier cases remain unresolved.

The [400-sample extension](trials/brake-400.json) preserved the preceding results. It has 294 stable successes, 60 misses, 45 step-sensitive cases and one invalid run. Seven remain unresolved. The new flag at sample 397 switched from a hold at 0.125 ms to a miss at 0.0625 ms, just 0.012 mm outside the 6 mm radius. Its final motion between resolutions exceeded that margin.

The [440-sample check](trials/brake-440.json) has 329 holds, 63 misses, 47 step-sensitive cases and one invalid run. Seven remain unresolved. The two new flags came from bumper perturbations. Sample 406 held at all four resolutions. Sample 420 held at 0.5 ms and missed at each finer step.

The [480-sample check](trials/brake-480.json) recorded 358 holds, 70 misses, 51 step-sensitive cases and one invalid run. It reproduced all 440 earlier outcomes selected for refinement. Samples 447 and 453 changed verdict at the first halving in opposite directions. Samples 468 and 479 moved more than 2 mm. All four passed the final stability check, leaving seven earlier cases unresolved.

The [520-sample check](trials/brake-520.json) recorded 391 holds, 73 misses, 55 step-sensitive cases and one invalid run. All previously refined histories were reproduced. Samples 492, 500 and 516 switched from hold to miss at the first halving. Sample 509 switched from miss to hold. The finer verdicts agreed, but sample 492 still failed the stability check. Eight cases remain unresolved.

The [560-sample check](trials/brake-560.json) recorded 426 holds, 76 misses, 57 step-sensitive cases and one invalid run. It reproduced every previous refinement. Samples 521 and 528 shifted by more than 2 mm on the first halving, then retained their holds at all four steps. Their two finest landings differed by 0.241 and 0.398 mm respectively. Eight earlier cases remain unresolved.

The [600-sample check](trials/brake-600.json) reproduced the previous refinements and recorded 455 holds, 83 misses, 61 step-sensitive cases and one invalid run. Nine cases remain unresolved. Sample 598 held at all four resolutions, yet the last two landing positions differed by 0.998 mm against just 0.694 mm of clearance at the closer boundary.

The [640-sample check](trials/brake-640.json) reproduced every earlier refinement. It recorded 481 holds, 92 misses, 66 step-sensitive cases and one invalid run. Nine cases remain unresolved. Sample 629 held, missed, then held twice on successive halvings. Its last shift was 0.562 mm against a 0.649 mm margin.

The [680-sample check](trials/brake-680.json) preserved all earlier refinements. It recorded 508 holds, 101 misses, 70 step-sensitive cases and one invalid run. All four newly flagged cases resolved at finer steps. The same nine remain unresolved.

The [720-sample check](trials/brake-720.json) retained the earlier results and recorded 539 holds, 105 misses, 75 step-sensitive cases and one invalid run. Ten cases remain unresolved. Sample 699 alternated between hold and miss on all three halvings. Its last shift was 0.391 mm against a 0.125 mm margin.

The [760-sample check](trials/brake-760.json) retained all earlier refinements and recorded 571 holds, 111 misses, 77 step-sensitive cases and one invalid run. Both newly flagged cases, 725 and 743, resolved at finer steps. Ten remain unresolved.

The [800-sample check](trials/brake-800.json) reproduced the earlier refinements and recorded 598 holds, 116 misses, 84 step-sensitive cases and two invalid runs. Thirteen remain unresolved. In samples 766, 793 and 798 the landing shift still exceeded the smaller scoring margin at the two finest steps. [Sample 785](trials/glides-785.json) failed the support check at 0.5 ms and held at the three finer steps. With the same commands and the three-point base it held at all four steps. The original rejection remains in the count.

[Two additional step halvings](trials/glides-fine-800.json) tested seven of those unresolved cases at 0.03125 and 0.015625 ms. Six met the landing stability criterion on the original base. The verdict for 397 still changed. With glides, 492 and 798 exceeded the landing margin, 598 had an invalid run and 793 changed verdict. These additional runs leave the original four-step classification intact.

### Three-point support for Blind Brake

The [new glides](../../tasks/lab/blind_brake.py) on seeds 128–143 leave the original runs reproducible. Each base is recessed by 1 mm. Three fixed spherical feet of radius 1.8 mm sit 120° apart on a circle of radius 16.8 mm. They slide on the worktop with the original contact friction. The core retains collision, so it can still hit the table if the puck tips. The assembly keeps the original mass, center of mass and inertia by assumption.

On [the same sample 208 commands](trials/glides.json), all four integrations held. The core never contacted the table. At 8.910 s each foot supported 0.26323 N and the vertical velocity was zero. Maximum table overlap across the four runs was 0.01677 mm. The finest two landings still differed by 0.553 mm. All 48 nominal reference cases passed at both tested resolutions with at most 0.487 mm penetration anywhere on the rig.

We also repeated four previously unresolved perturbations. At the two finest steps, samples 13, 30 and 155 had stable verdicts by the radial margin test. All three still flipped at coarser steps. Sample 28 remains unresolved with a 0.217 mm shift against a 0.166 mm margin. These results test a different physical geometry. Friction, inertia and compliance still need hardware measurements. Reproduce with `python -m tools.check_brake_glides --out runs/glides.json`.

With the same commands and perturbations, the [glides on 242 and 262](trials/glides-280.json) also failed the four-step stability check. On 242 the finest landings shifted by 0.557 mm against a 0.121 mm margin. On 262 the verdict flipped again. The new contact geometry alone does not address these sensitivities.

Two [additional integrations](trials/glides-fine-280.json) at 0.03125 and 0.015625 ms kept the 100 Hz motor trajectory fixed. We repeated all four earlier resolutions and verified their original landings. Sample 262 missed at both extra steps. The landing shifts of 0.098 mm on the original base and 0.063 mm with glides fell within the respective margins of 0.376 and 0.368 mm. **Sample 242 remains unresolved** on both geometries. Its original base moved 0.123 mm against only 0.007 mm of margin. With glides, two successes became two misses as integration was refined further. This offline experiment leaves both the scored task and the original four-step classifications unchanged.

```bash
python -m tools.refine_brake --pairs 600 --out runs/brake-600.json
python -m tools.check_brake_glides --indices 242 262 --out runs/glides-280.json
python -m tools.check_brake_glides --indices 242 262 --fine --out runs/glides-fine-280.json
python -m tools.check_brake_glides --indices 13 28 30 155 --fine --out runs/glides-fine-320.json
```

In the [six-step repeat of the other four cases](trials/glides-fine-320.json), the first four integrations exactly reproduced both base geometries and all command hashes. At the two finest steps both bases missed on 13 and 28 and held on 155. On 30 the original base missed twice. **With glides, 30 flipped from a hold to a miss** as the landing shifted by 1.462 mm against a 0.385 mm margin. Together with 242 this leaves two examples where the three-foot design still fails the six-step check. Further refinement can expose a new instability even when two earlier steps agree.

The [840-sample check](trials/brake-840.json) retains all 800 earlier results. There are now 625 holds, 121 misses, 92 step-sensitive cases and two invalid runs. Fifteen cases remain unresolved at the finest steps in this check.

The [880-sample check](trials/brake-880.json) retains the earlier refinements. It recorded 654 holds, 125 misses, 99 step-sensitive cases and two invalid runs. Sixteen remain unresolved.

The [920-sample check](trials/brake-920.json) added 31 holds, four misses, four step-sensitive cases and one invalid run. Seventeen cases remain unresolved overall.

The [960-sample check](trials/brake-960.json) added 30 holds, six misses and four step-sensitive cases. Sample 933 remains unresolved after refinement, bringing the total to 18.

The [1,000-sample check](trials/brake-1000.json) added 30 holds, four misses and six step-sensitive cases. Samples 980 and 982 remain unresolved. The [1,040-sample check](trials/brake-1040.json) added another 29 holds, six misses and five step-sensitive cases. The unresolved count stayed at 20.

The [1,080-sample check](trials/brake-1080.json) added 23 holds, eight misses and nine step-sensitive cases. On sample 1062, the two finest simulations differed by 0.625 mm against a smaller radial margin of just 0.022 mm. This brings the unresolved count to 21.

The [1,120-sample check](trials/brake-1120.json) added 29 holds, five misses and six step-sensitive cases. Samples 1080 and 1095 bring the unresolved count to 23.

The [1,160-sample check](trials/brake-1160.json) added 30 holds, eight misses and two step-sensitive cases. Both new cases resolved at finer steps. The unresolved count stayed at 23.

The [1,200-sample check](trials/brake-1200.json) added 32 holds, three misses and five step-sensitive cases. The [1,240-sample check](trials/brake-1240.json) added 30 holds, five misses and five step-sensitive cases. All ten new cases resolved on refinement. The cumulative counts remained at 23 unresolved and three invalid.

The [1,280-sample check](trials/brake-1280.json) added 27 holds, seven misses, five step-sensitive cases and one invalid case. Sample 1246 exceeded the penetration limit at 0.25 and 0.0625 ms. All four invalid cases are counted separately from the 23 unresolved step-sensitive cases.

### Earlier boundary cases

The worker flagged [sample 5](trials/refined-005.json), a mass perturbation of level 3 seed 5. The same commands missed the 4.5 mm radius at 0.50 ms and passed at three finer resolutions. Radial errors were 4.6854, 4.2706, 3.7257 and 3.5881 mm at 0.50, 0.25, 0.125 and 0.0625 ms respectively. The original classification remains step-sensitive. This is a stress case outside the scored presets. Reproduce the four integrations without modifying the running journal using `python tools/continuous_lab.py --refine-index 5`.

The [next boundary case](trials/refined-013.json) remains **unresolved**. In sample 13 the amber masses increased by 4.81% and the blue masses fell by 3.28%. The 6 mm scoring radius yielded pass, miss, pass, miss as integration steps halved. The finest two simulations put the receiver 5.931 and 6.416 mm from the target. Their landing positions differed by 0.493 mm, larger than the smaller 0.069 mm margin to the cutoff.

[Sample 85](trials/refined-085.json) missed at 0.50 ms despite finishing just 2.717 mm from the center of an 8 mm target. The first and last samples of its 250 ms hold both passed. The new hold trace caught one rejected sample out of 500, exactly 22 ms into the hold. The front blue puck's angular speed reached 0.2030 rad/s against the 0.2 rad/s limit. The finer steps of 0.25, 0.125 and 0.0625 ms had zero rejected samples. The original classification stays step-sensitive. Use `python tools/continuous_lab.py --refine-index 85` to capture the first failing state at each resolution. The continuous worker keeps its existing journal format.

The offline `--refine-index` diagnostic now sums the horizontal force on the blue bumper over each loaded substep and measures center velocities at the last loaded substep. From 0.125 to 0.0625 ms, the blue bumper impulse rose from 0.02941 to 0.02958 N·s and the blue exit speed rose from 0.3989 to 0.4013 m/s. A change of verdict, invalid physics or a position shift exceeding the smaller radial margin flags the two finest simulations for further inspection. This diagnostic leaves the original study and benchmark scores intact.

The development loop is separate from the worker. On each pass, check pending results and Git changes, retain failed trials, run a new control or fix a specific defect, and have an independent critic inspect the evidence. Verify replay before publishing. A single accepted inspection closes only that trial.

1. Compare frozen, swapped and image-based probe feedback on unseen contact conditions. Keep level, control mode and action budget fixed.
2. Test direct servo control through the revised apertures and compare earlier-view interventions on held-out offsets. Include a task where the hidden state changes during manipulation. Verify a physical solution and test simple rules before attributing failures to reasoning.
3. Measure contact force sensitivity and film the same camera pose on a real setup before inferring transfer. Compare camera calibration, puck trajectories, stop distances, force traces and repeatability. Record the measurement uncertainty. Keep appearance, physical fidelity and task difficulty as separate findings.

The checked-in trials replay offline. For example, `reasoning-bench replay docs/research/trials/vision-001` checks the recorded actions and physical outcomes. New model evaluations are stochastic.
