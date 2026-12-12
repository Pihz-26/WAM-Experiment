# Exploratory extension before DreamWAM inference
Use authentic clean and post-slip observations at step 32 from all odd cabinet IDs. Re-render 256 px views, transform per release, fixed canonical prompt and seed. Execute one real 32-step chunk on each matched history without replanning. Inspect opening, arm displacement and object rise at 10 and 32. Also cross the RGB pair and full robot state, without executing inconsistent inputs, to localize action sensitivity. Unit is reset. Do not treat these as full-episode policy success, generative video fidelity or causal proof of an internal representation.

## On-policy follow-up
Because the scripted handoff may itself induce distribution shift, add a small check starting from original resets 1,3,5,7,9,11. Replan every ten steps, stop at first success or 200. After a 2 cm rise apply low friction for 24 ticks on the second branch, reusing all already issued chunks through the fork. Include all attempts. This is exploratory, not a benchmark score.

## Expansion after first six
Pilot cases included both a successful re-lift after a drop and an intervention without a drop. Run all odd test IDs through 49, without selecting by outcome. Report treatment effect over all pairs and descriptive recovery conditional on bottle height <=1 cm above table at end of 24-tick window. Do not conflate friction intervention and actual drop. Check 0.5 and 2 cm thresholds. Report initial six separately in the individual results. Keep 200-step cutoff. Check prefix equality even on cached runs.

Additional diagnostic: apply fixed 2 mm aperture test on the policy traces at 8, 16 and 24 ticks after fork. Freeze the nominal reference at the scripted held calibration-independent training mean (tick 32). This uses privileged event timing, is evaluated against the 24-tick low-height criterion on each branch, and never changes the policy.

## Exploratory brake intervention (after inspecting IDs 1..11; lock for IDs 13..49)
In pilot rollouts the bottle sometimes travels laterally with a slipping grasp. A fast stop may limit this motion even before replanning. Trigger from the first tick with closing command, gap below 10 mm and hand height >2 cm above running minimum. Compare immediate zero translation/rotation and open commands vs the same override deferred to the next 10-tick boundary vs normal policy. Score horizontal distance from original bottle position at 24 ticks after intervention start. Freeze rule for the remaining 19. Include all perturbed attempts. Count false stops in clean pairs. This measures containment, not completion. No pose or predicate input to the trigger.

## Exploratory timing reference
After the first 14 pairs, add a privileged timing sweep: apply the same zero-motion/open override at the simulation fork or 2, 4, 8, 16 ticks later. Run all 25 treated resets. Report horizontal distance at tick +24 for all, with a separate comparison conditional on low bottle under the original treatment. Oracle timing unavailable to a deployed controller. Opening can itself drop the bottle; this diagnostic is not a recommended recovery policy.
