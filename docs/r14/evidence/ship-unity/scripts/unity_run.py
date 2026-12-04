import sys,os,time
sys.path.insert(0,r"C:\Projects\vrchat-avatar-factory\worktrees\relay-producer-integration")
from pathlib import Path
from factory.avatar import bridge, editor_lock
from factory.vrchat import probe as probes
from factory.supervisor.lease import WriterLease, LeaseError
REPO=Path(r"C:\Projects\vrchat-avatar-factory\worktrees\relay-producer-integration")
project=Path(sys.argv[1]); method=sys.argv[2]; log=Path(sys.argv[3]); extra=sys.argv[4:]; batch=os.environ.get("UNITY_BATCH","0")=="1"
editor=bridge.find_editor(REPO)
argv=[editor["path"]]+(["-batchmode","-nographics"] if batch else [])+(["-quit"] if os.environ.get("UNITY_QUIT")=="1" else [])+["-projectPath",str(project),"-executeMethod",method,"-logFile",str(log)]+extra
work=log.parent
while True:
    st=editor_lock.observe(project,work)
    if not st.may_launch: print("editor holds project",st.as_dict()); time.sleep(20); continue
    try:
        with WriterLease(REPO,resource="unity",holder="mission:"+method,timeout=60):
            t=time.time(); r=probes.run_command(argv,timeout=3000); print("rc",r.returncode,"seconds",round(time.time()-t,1)); sys.exit(r.returncode)
    except LeaseError as e: print("lease busy",str(e)[:100]); time.sleep(20)
