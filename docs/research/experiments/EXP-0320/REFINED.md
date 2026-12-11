# EXP-0320 point-star and zero-tau cloud contraction follow-up

The single-FMA native run passed 448² and stopped at the 1344² exact emission comparison. Five of 324 fine emission words differed by 1 ULP, with all 540 fine non-emission words exact. The two captures, receipts and analysis remain under their original scratch paths. The offline diagnosis in /tmp/rosse-exp0320-fma-diagnosis.6T9HyT predicts all 324 measured fine native-to-stock ULP deltas after adding two detached contractions. The absolute CPU replay has one distinct fine 1-ULP residual where the GPU texts already agreed.

The new test retains the previous fast diffuse stellar FMA and changes only the detached point-star accumulation and zero-tau volumetric emission accumulation. It makes no change to positive-depth updates, stock computations, event fields, held ray coordinates or exact acceptance gates. It requests the same one Chromium launch, same two stock frames, same paired private dispatches and invalid-plan canaries, and the same independent signed closure against the stock terminal. The CPU result is a hypothesis for this native test. It is not a backend instruction trace or acceptance at the finer resolution.

    sh /tmp/rosse-exp0320-fma-refined.AivYgS/launch.sh /tmp/rosse-exp0320-fma-refined-native-first

Use a new run directory, loopback port 5920 and the same 150-second outer bound with three seconds of cleanup. The launcher runs once in the assigned lane.
