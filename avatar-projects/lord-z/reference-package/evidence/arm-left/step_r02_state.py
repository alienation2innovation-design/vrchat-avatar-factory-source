"""Write the pose step's recorded proximity and corrective values (read-only).  ARGS: out=<json under candidate/; appended as one line>  label=<name>"""
p = D / "candidate" / str(ARGS["out"])
with open(p, "a") as f:
    f.write(json.dumps({"label": str(ARGS["label"]), "pose": STATE.get("pose_label"), "proximity": STATE.get("proximity"), "value": STATE.get("corrective_value")}) + "\n")
