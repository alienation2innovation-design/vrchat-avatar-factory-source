"""READ: the body material's image nodes (size, path, colour space) and how they are wired.  Writes candidate/body_material.json.  Nothing is changed."""
m = bpy.data.materials["Lord_Z_Body"]
rows = []
for n in m.node_tree.nodes:
    row = {"type": n.type, "name": n.name, "label": n.label}
    if n.type == "TEX_IMAGE" and n.image:
        row.update({"image": n.image.name, "size": list(n.image.size), "filepath": n.image.filepath, "colorspace": n.image.colorspace_settings.name, "channels": n.image.channels, "packed": bool(n.image.packed_file),
                    "to": [[l.to_node.type, l.to_socket.name] for o_ in n.outputs for l in o_.links]})
    if n.type == "NORMAL_MAP":
        row.update({"strength": n.inputs["Strength"].default_value, "space": n.space, "uv_map": n.uv_map})
    rows.append(row)
(D / "candidate" / "body_material.json").write_text(json.dumps({"material": m.name, "users": m.users, "nodes": rows}, indent=1))
