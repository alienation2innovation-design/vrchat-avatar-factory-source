"""Lord Z authoring modules. NOT STANDALONE.

Every module here is reached only through the closed dispatcher
`blender_scripts/authoring/lord_z_component_stage.py`, which
`tools.lb_qa.run_stage` launches inside a held capacity-1 transaction.
Each public mutation entrypoint asserts the inherited transaction
itself; the dispatcher's assertion is defence in depth, not a
substitute.

`common`            -- job loading, snapshot rehash, LF JSON, AuthoringContext
`foundation_probe`  -- raw measurement of the bound sources; mutates nothing
`import_sources`    -- the measurement scene: exact sources imported,
                       scaled, inventoried, boarded, saved and vouched for
`source_board`      -- camera rigs and board rows; drives no operator
`component_runner`  -- `run_author`: the one seam later component modules
                       are reached through, inside the same transaction
`hand_source`       -- hand bindings, the recorded reflection, per-side
                       measurement, region/preservation/wrist checks; pure
`hand_boards`       -- the seven-camera matched hand packet; pure
`hands_digits`      -- `measure-hands` on the P-8k candidates and the
                       `author-component` action for hands-digits
`head_face_ears`    -- the shipped head's methods on the new source and
                       `measure-head`: frame, ear roots, iris-colour eyes
`head_boards`       -- the eight-camera head packet; pure
`review_packet`     -- the packet shape every component shares; pure
`body_core`         -- the seven body regions from the foundation's
                       stations, ownership, budgets, the shared author
                       (data API only; the operators are lent by the
                       registered module)
`body_boards`       -- close-ups plus whole-body context; pure
`torso_back_pelvis`, `neck_shoulders`, `upper_arms_elbows`,
`forearms_wrists`, `thighs_knees`, `lower_legs_ankles_feet`, `tail`
                    -- the seven registered `author-component` actions
"""
