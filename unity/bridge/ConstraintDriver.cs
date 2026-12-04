// Solve VRChat constraints INSIDE the editor probe, and say whether it could.
//
// WHY. verify-7988c601 (2026-09-29): four VRC Aim twist helpers declared,
// added, active and locked -- and every one INERT in the probe (0.0003 mm of
// influence over 69 driven poses). VRC constraints are executed by
// VRC.Dynamics.VRCConstraintManager in the VRChat client's update loop; an
// editor batch probe that calls SetHumanPose and bakes never ticks it, so
// the helpers never moved and the run could say nothing about the mechanism.
//
// WHAT. The SDK (3.10.4, VRC.Dynamics.dll metadata) exposes
// VRCConstraintManager.CanExecuteConstraintJobsInEditMode, Initialize,
// Sdk_ManuallyRefreshGroups, UpdateConstraints and PostUpdateConstraints.
// Their exact signatures are not public API, so they are found by
// REFLECTION at runtime and every member found, called, skipped or failed
// is REPORTED. Solve() runs after every pose, before transforms are read or
// the mesh is baked. If nothing can be driven, the report says so and the
// helpers stay INERT in the data -- the helper gate then refuses; nothing
// here pretends they ran.
using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using UnityEngine;

namespace AvatarFactory
{
    public static class ConstraintDriver
    {
        private static Type _manager;
        private static object _instance;
        private static MethodInfo _update;
        private static MethodInfo _postUpdate;
        private static bool _ready;
        private static int _solves;
        private static readonly List<string> _log = new List<string>();
        private static Component[] _constraints = new Component[0];
        private static PropertyInfo _groupIndex;
        private static bool _checkedAfterFirstSolve;
        private static bool _runtimePathForced;

        private const BindingFlags Any = BindingFlags.Public | BindingFlags.NonPublic
                                         | BindingFlags.Static | BindingFlags.Instance;

        private static Type Find(string fullName)
        {
            foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
            {
                Type t = null;
                try { t = asm.GetType(fullName, false); } catch { }
                if (t != null) return t;
            }
            return null;
        }

        private static object Target(MemberInfo m)
        {
            var mi = m as MethodInfo;
            if (mi != null) return mi.IsStatic ? null : _instance;
            var pi = m as PropertyInfo;
            if (pi != null) return (pi.GetGetMethod(true) ?? pi.GetSetMethod(true)).IsStatic ? null : _instance;
            return null;
        }

        private static object[] Args(MethodInfo m, GameObject root)
        {
            var ps = m.GetParameters();
            var args = new object[ps.Length];
            for (var i = 0; i < ps.Length; i++)
            {
                var pt = ps[i].ParameterType;
                var elem = pt.IsArray ? pt.GetElementType()
                    : (pt.IsGenericType ? pt.GetGenericArguments().FirstOrDefault() : null);
                if (elem != null && typeof(Component).IsAssignableFrom(elem) && root != null)
                {
                    var found = root.GetComponentsInChildren(elem, true);
                    if (pt.IsArray)
                    {
                        var arr = Array.CreateInstance(elem, found.Length);
                        for (var k = 0; k < found.Length; k++) arr.SetValue(found[k], k);
                        args[i] = arr;
                    }
                    else
                    {
                        var list = (IList)Activator.CreateInstance(typeof(List<>).MakeGenericType(elem));
                        foreach (var c in found) list.Add(c);
                        args[i] = list;
                    }
                }
                else if (ps[i].HasDefaultValue) args[i] = ps[i].DefaultValue;
                else if (pt == typeof(bool)) args[i] = true;
                else if (pt.IsValueType) args[i] = Activator.CreateInstance(pt);
                else args[i] = null;
            }
            return args;
        }

        private static string Sig(MethodInfo m)
        {
            return (m.IsStatic ? "static " : "") + m.Name + "("
                   + string.Join(", ", m.GetParameters().Select(p => p.ParameterType.Name).ToArray()) + ")";
        }

        private static bool Call(string name, GameObject root)
        {
            var ms = _manager.GetMethods(Any).Where(x => x.Name == name).ToArray();
            if (ms.Length == 0) { _log.Add(name + ": NOT FOUND"); return false; }
            foreach (var m in ms.OrderBy(x => x.GetParameters().Length))
            {
                try
                {
                    m.Invoke(Target(m), Args(m, root));
                    _log.Add(Sig(m) + ": called");
                    return true;
                }
                catch (Exception e)
                {
                    var inner = e.InnerException ?? e;
                    _log.Add(Sig(m) + ": FAILED " + inner.GetType().Name + ": " + inner.Message);
                }
            }
            return false;
        }

        //: once per probe run, after the avatar is in the scene
        public static JsonObj Setup(GameObject root)
        {
            _log.Clear();
            _ready = false;
            _solves = 0;
            _manager = Find("VRC.Dynamics.VRCConstraintManager");
            if (_manager == null)
            {
                _log.Add("VRC.Dynamics.VRCConstraintManager: type NOT FOUND in the loaded assemblies");
                return Report();
            }
            // a singleton instance, if the manager is one
            foreach (var p in _manager.GetProperties(Any).Where(p => p.PropertyType == _manager))
            {
                try { _instance = p.GetValue(null); if (_instance != null) { _log.Add("instance via " + p.Name); break; } }
                catch { }
            }
            if (_instance == null)
            {
                foreach (var f in _manager.GetFields(Any).Where(f => f.FieldType == _manager && f.IsStatic))
                {
                    _instance = f.GetValue(null);
                    if (_instance != null) { _log.Add("instance via field " + f.Name); break; }
                }
            }
            var edit = _manager.GetProperty("CanExecuteConstraintJobsInEditMode", Any);
            if (edit != null && edit.CanWrite)
            {
                try { edit.SetValue(Target(edit), true); _log.Add("CanExecuteConstraintJobsInEditMode = true"); }
                catch (Exception e) { _log.Add("CanExecuteConstraintJobsInEditMode: FAILED " + (e.InnerException ?? e).Message); }
            }
            else _log.Add("CanExecuteConstraintJobsInEditMode: NOT SETTABLE");
            var init = _manager.GetProperty("IsInitialized", Any);
            var initialized = false;
            try { initialized = init != null && (bool)init.GetValue(Target(init)); } catch { }
            if (!initialized) Call("Initialize", root);
            _log.Add("IsInitialized was " + initialized);
            // REGISTER every constraint: VRC constraints register in OnEnable,
            // which an editor batch script that ADDED them never triggered
            // (verify-7988c601-...034206Z: 139 solves, every helper 0.00 deg)
            var baseType = Find("VRC.Dynamics.VRCConstraintBase");
            var constraints = baseType != null && root != null
                ? root.GetComponentsInChildren(baseType, true) : new Component[0];
            _constraints = constraints;
            _log.Add("constraints under the root: " + constraints.Length);
            var register = _manager.GetMethods(Any).FirstOrDefault(m => m.Name == "RegisterConstraint"
                                                                       && m.GetParameters().Length == 1);
            var apply = baseType == null ? null : baseType.GetMethod("ApplyConfigurationChanges", Any);
            var groupIndex = baseType == null ? null : baseType.GetProperty("LatestValidExecutionGroupIndex", Any);
            _groupIndex = groupIndex;
            var registered = 0;
            foreach (var c in constraints)
            {
                try { if (apply != null) apply.Invoke(c, Args(apply, root)); }
                catch (Exception e) { _log.Add(c.name + " ApplyConfigurationChanges FAILED " + (e.InnerException ?? e).Message); }
                try
                {
                    if (register != null) { register.Invoke(register.IsStatic ? null : _instance, new object[] { c }); registered++; }
                }
                catch (Exception e) { _log.Add(c.name + " RegisterConstraint FAILED " + (e.InnerException ?? e).Message); }
            }
            _log.Add(register == null ? "RegisterConstraint NOT FOUND" : "registered " + registered + " of " + constraints.Length);
            Call("Sdk_ManuallyRefreshGroups", root);
            if (groupIndex != null)
            {
                foreach (var c in constraints)
                {
                    object gi = null;
                    try { gi = groupIndex.GetValue(c); } catch { }
                    _log.Add(c.name + " execution group " + (gi ?? "?"));
                }
            }
            _update = _manager.GetMethods(Any).Where(m => m.Name == "UpdateConstraints")
                              .OrderBy(m => m.GetParameters().Length).FirstOrDefault();
            _postUpdate = _manager.GetMethods(Any).Where(m => m.Name == "PostUpdateConstraints")
                                  .OrderBy(m => m.GetParameters().Length).FirstOrDefault();
            _ready = _update != null;
            _checkedAfterFirstSolve = false;
            _runtimePathForced = false;
            State("after setup");
            _log.Add(_ready ? "solve = " + Sig(_update) + (_postUpdate != null ? " + " + Sig(_postUpdate) : "")
                            : "UpdateConstraints NOT FOUND: constraints cannot be solved in this probe");
            return Report();
        }

        private static object Static(string field)
        {
            var f = _manager == null ? null : _manager.GetField(field, Any);
            try { return f == null ? "NOT FOUND" : f.GetValue(null); } catch (Exception e) { return "FAILED " + e.Message; }
        }

        private static int Moved(Quaternion[] before, string what)
        {
            var n = 0;
            var parts = new List<string>();
            for (var i = 0; i < _constraints.Length && before != null; i++)
            {
                var d = Quaternion.Angle(before[i], _constraints[i].transform.localRotation);
                if (d > 0.01f) n++;
                parts.Add(_constraints[i].name + " " + d.ToString("0.###"));
            }
            _log.Add(what + ": helpers turned by the solve (deg): " + string.Join(", ", parts.ToArray()));
            return n;
        }

        private static int ValidGroups()
        {
            var n = 0;
            foreach (var c in _constraints)
            {
                try { if (_groupIndex != null && (int)_groupIndex.GetValue(c) >= 0) n++; } catch { }
            }
            return n;
        }

        private static void State(string when)
        {
            var reg = _manager.GetMethods(Any).FirstOrDefault(m => m.Name == "IsConstraintRegistered");
            var registered = 0;
            foreach (var c in _constraints)
            {
                try { if (reg != null && (bool)reg.Invoke(null, new object[] { c })) registered++; } catch { }
            }
            var managed = Static("_constraintsManaged");
            var count = managed is ICollection ? ((ICollection)managed).Count.ToString() : Convert.ToString(managed);
            _log.Add(when + ": isPlaying=" + Application.isPlaying + " _isEditor=" + Static("_isEditor")
                     + " _canExecuteConstraintJobsInEditMode=" + Static("_canExecuteConstraintJobsInEditMode")
                     + " _instanceInitialized=" + Static("_instanceInitialized")
                     + " managed=" + count + " registered=" + registered + "/" + _constraints.Length
                     + " valid_groups=" + ValidGroups());
        }

        //: after a pose is applied, before it is read or baked
        public static void Solve(GameObject root)
        {
            if (!_ready || Application.isPlaying) return;
            try
            {
                var before = _checkedAfterFirstSolve ? null : _constraints.Select(c => c.transform.localRotation).ToArray();
                _update.Invoke(Target(_update), Args(_update, root));
                if (_postUpdate != null) _postUpdate.Invoke(Target(_postUpdate), Args(_postUpdate, root));
                _solves++;
                if (!_checkedAfterFirstSolve)
                {
                    _checkedAfterFirstSolve = true;
                    State("after the first solve");
                    var moved = Moved(before, "editor-path solve");
                    if (moved == 0 && _constraints.Length > 0 && !_runtimePathForced)
                    {
                        // the editor path grouped nothing: run the manager on
                        // the path the VRChat CLIENT executes (_isEditor false)
                        var f = _manager.GetField("_isEditor", Any);
                        if (f != null)
                        {
                            f.SetValue(null, false);
                            _runtimePathForced = true;
                            _log.Add("RUNTIME PATH FORCED: _isEditor = false (the client's execution path)");
                            var register = _manager.GetMethods(Any).FirstOrDefault(m => m.Name == "ReRegisterConstraint");
                            foreach (var c in _constraints)
                            {
                                try { if (register != null) register.Invoke(null, new object[] { c }); } catch (Exception e)
                                { _log.Add(c.name + " ReRegisterConstraint FAILED " + (e.InnerException ?? e).Message); }
                            }
                            Call("Sdk_ManuallyRefreshGroups", root);
                            var before2 = _constraints.Select(c => c.transform.localRotation).ToArray();
                            _update.Invoke(Target(_update), Args(_update, root));
                            if (_postUpdate != null) _postUpdate.Invoke(Target(_postUpdate), Args(_postUpdate, root));
                            State("after the runtime-path solve");
                            Moved(before2, "runtime-path solve");
                        }
                    }
                }
            }
            catch (Exception e)
            {
                _ready = false;
                var inner = e.InnerException ?? e;
                _log.Add("solve FAILED after " + _solves + " solves: " + inner.GetType().Name + ": " + inner.Message);
            }
        }

        public static JsonObj Report()
        {
            return new JsonObj().Set("ready", _ready).Set("solves", _solves)
                .Set("runtime_path_forced", _runtimePathForced)
                .SetStrings("log", _log)
                .Set("note", "VRC constraints are solved by the VRChat client's update loop; this probe drives "
                             + "VRCConstraintManager by reflection after every pose. `ready` false or a failed "
                             + "solve leaves the helpers unsolved and the data says so (helper_influence INERT).");
        }
    }
}
