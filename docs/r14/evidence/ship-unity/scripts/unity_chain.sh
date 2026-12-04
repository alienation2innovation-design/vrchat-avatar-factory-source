#!/bin/bash
# usage: unity_chain.sh PROJECT_TAG   (rebuilds prefab, toggles, FX; no capture)
cd C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration
U=C:/Projects/vrchat-avatar-factory/builds/_unity; P=$U/lord-z-ship-$1; M=C:/Users/developer/AppData/Local/Temp/claude/mission; S=C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship
cp $S/lord-z-asm-v5i-ship-$1.fbx $P/Assets/LordZ/Model/lord-z.fbx
cp tools/phase/LordZShip.cs.txt $P/Assets/Editor/LordZShip.cs; cp unity/review/AFCapture/*.cs $P/Assets/AFCapture/Editor/
UNITY_BATCH=1 UNITY_QUIT=1 python $M/unity_run.py $P LordZShip.Build $M/unity-build-$1.log 2>&1 | tail -1; echo "compile errors: $(grep -c 'error CS' $M/unity-build-$1.log)"
UNITY_BATCH=1 python $M/unity_run.py $P AFToggles.Build $M/unity-toggles-$1.log -afPrefab Assets/LordZ/Prefabs/LordZ_Ship.prefab -afOutPrefab Assets/LordZ/Prefabs/LordZ_Ship_Toggles.prefab -afToggleDir Assets/LordZ/Toggles -afReport "$M/toggles-$1.txt" 2>&1 | tail -1
UNITY_BATCH=0 python $M/unity_run.py $P AFFx.Build $M/unity-fx-$1.log -afFxSpec "$M/fx_spec.json" 2>&1 | tail -1
grep -c "^ERROR" $M/fx-z2f.txt
