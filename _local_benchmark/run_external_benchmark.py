"""Reproducible B2/B3 vs Pela/Rapfi external-engine benchmark.

Runs each fixed opening in its own two-game `-repeat` invocation. Faulted
attempts are retained under raw/ and excluded from W/D/L.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, re, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CONFIG_PATH = HERE / "external_benchmark_config.json"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_opening(text):
    out=[]; i=0
    while i < len(text):
        x=ord(text[i].lower())-97; i+=1; j=i
        while j<len(text) and text[j].isdigit(): j+=1
        if j==i: raise ValueError(f"malformed opening {text!r}")
        y=int(text[i:j])-1; i=j; out.append((x,y))
    return out


def validate_opening(text,n,k):
    moves=parse_opening(text)
    if len(moves)<2 or len(set(moves))!=len(moves): raise ValueError(f"short/duplicate opening: {text}")
    if any(not(0<=x<n and 0<=y<n) for x,y in moves): raise ValueError(f"opening out of bounds: {text}")
    board={}
    for ply,(x,y) in enumerate(moves):
        player=1+ply%2; board[x,y]=player
        for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
            length=1
            for sign in (-1,1):
                xx,yy=x+sign*dx,y+sign*dy
                while board.get((xx,yy))==player:
                    length+=1; xx+=sign*dx; yy+=sign*dy
            if length>=k: raise ValueError(f"opening already wins: {text}")
    return moves


def coords_sgf(opening):
    return [chr(97+x)+chr(97+y) for x,y in parse_opening(opening)]


def records(path):
    return re.findall(r"\(;.*?\)", Path(path).read_text(encoding="utf-8",errors="replace"), re.S)


def properties(rec):
    # SGF properties are commonly adjacent (for example PB[x]PW[y]); do not
    # depend on whitespace. Handle escaped characters inside values.
    found = {}
    for match in re.finditer(r"([A-Z]+)\[((?:\\.|[^\]\\])*)\]", rec):
        found[match.group(1)] = re.sub(r"\\(.)", r"\1", match.group(2))
    return found


def prop(rec, key):
    return properties(rec).get(key, "")


def decode(rec,ai,opp,opening_id,opening):
    pb,pw,result,reason=(prop(rec,x) for x in ("PB","PW","RE","TE"))
    if ai not in (pb,pw): raise ValueError(f"AI absent in SGF players {pb!r}/{pw!r}")
    color="black" if pb==ai else "white"
    if (pw if color=="black" else pb)!=opp: raise ValueError(f"unexpected rival in SGF {pb!r}/{pw!r}")
    if result=="0": winner="draw"; outcome="D"
    elif result.startswith("B+"): winner="black"; outcome="W" if color==winner else "L"
    elif result.startswith("W+"): winner="white"; outcome="W" if color==winner else "L"
    else: raise ValueError(f"unknown SGF result {result!r}")
    moves=re.findall(r";([BW])\[([a-z]{2})\]C\[([^\]]*)\]",rec)
    prefix=[p for _,p,c in moves if c=="opening move"]
    if prefix!=coords_sgf(opening): raise ValueError(f"opening mismatch: expected {coords_sgf(opening)}, got {prefix}")
    ai_ms=opp_ms=0
    for side,_,comment in moves:
        m=re.fullmatch(r"(\d+)ms",comment)
        if m:
            if (side=="B")== (color=="black"): ai_ms+=int(m.group(1))
            else: opp_ms+=int(m.group(1))
    if any(s in reason.lower() for s in ("timeout","crash","illegal","error")): raise ValueError(f"fault reason {reason!r}")
    return {"opening_id":opening_id,"ai_color":color,"black":pb,"white":pw,"winner":winner,"outcome":outcome,"result":result,"reason":reason,"plies":len(moves),"ai_move_time_seconds":ai_ms/1000,"opponent_move_time_seconds":opp_ms/1000}


def reports(out,games,failures,metadata):
    out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps({"metadata":metadata,"games":games,"failed_attempts":failures},indent=2)+"\n",encoding="utf-8")
    fields=["group","config","opponent","opening_id","game_in_pair","ai_color","black","white","winner","outcome","result","plies","ai_move_time_seconds","opponent_move_time_seconds","raw_dir"]
    with (out/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows({k:g.get(k,"") for k in fields} for g in games)
    rows=["# External-engine benchmark","","15x15 freestyle (rule 0), 0.2 seconds per move. Each of ten fixed openings is played once with each engine as Black.","","| Config | Opponent | Games | W | D | L | Black W/D/L | White W/D/L | Win rate |","|---|---|---:|---:|---:|---:|---|---|---:|"]
    for config in ("B2","B3"):
        for opp in ("Pela79","Rapfi04301"):
            group=[g for g in games if g["config"]==config and g["opponent"]==opp]
            if not group: continue
            w=sum(g["outcome"]=="W" for g in group); d=sum(g["outcome"]=="D" for g in group); l=sum(g["outcome"]=="L" for g in group)
            colors=[]
            for c in ("black","white"):
                cr=[g for g in group if g["ai_color"]==c]
                colors.append("/".join(str(sum(g["outcome"]==x for g in cr)) for x in ("W","D","L")))
            rows.append(f"| {config} | {opp} | {len(group)} | {w} | {d} | {l} | {colors[0]} | {colors[1]} | {w/len(group):.1%} |")
    rows += ["",f"Faulted attempts retained but excluded from scores: {len(failures)}.",""]
    (out/"summary.md").write_text("\n".join(rows),encoding="utf-8")


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manager",type=Path); p.add_argument("--python",type=Path,default=Path(sys.executable))
    p.add_argument("--pela",type=Path); p.add_argument("--rapfi",type=Path)
    p.add_argument("--runtime-dir",type=Path,default=Path("C:/gomoku-benchmark-tmp"))
    p.add_argument("--output-dir",type=Path,default=HERE/"results")
    p.add_argument("--pair-timeout",type=int,default=600); p.add_argument("--validate-only",action="store_true")
    p.add_argument("--initialize-only",action="store_true",help="create an empty result set and exit")
    p.add_argument("--resume",action="store_true",help="continue a matching result set and skip complete pairs")
    p.add_argument("--opening-ids",nargs="+",type=int,help="optional one-based opening IDs for smoke or resume")
    p.add_argument("--configs",nargs="+",choices=("B2","B3"),default=("B2","B3"))
    p.add_argument("--opponents",nargs="+",choices=("pela","rapfi"),default=("pela","rapfi"))
    a=p.parse_args(argv); cfg=json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    n,k,seed=cfg["board_size"],cfg["win_length"],cfg["seed"]; openings=cfg["openings"]
    if len(openings)!=10 or len(set(openings))!=10: raise SystemExit("configuration must contain ten distinct openings")
    for o in openings: validate_opening(o,n,k)
    if a.validate_only:
        print(f"validated {len(openings)} openings; seed={seed}; config sha256={digest(CONFIG_PATH)}")
        return 0
    paths={"manager":a.manager,"python":a.python,"pela":a.pela,"rapfi":a.rapfi,"adapter":HERE/"pbrain_adapter.py","ai":REPO/"assignment1"/"gomoku_ai.py"}
    if any(paths[x] is None for x in ("manager","pela","rapfi")): raise SystemExit("--manager, --pela and --rapfi are required")
    paths={key:Path(value).resolve() for key,value in paths.items()}
    missing=[f"{key}: {val}" for key,val in paths.items() if key!="python" and not val.is_file()]
    if missing: raise SystemExit("missing files: "+"; ".join(missing))
    runtime=a.runtime_dir.resolve()
    if not str(runtime).isascii(): raise SystemExit("runtime-dir must be ASCII-only")
    (runtime/"assignment1").mkdir(parents=True,exist_ok=True); (runtime/"_local_benchmark").mkdir(parents=True,exist_ok=True); (runtime/"openings").mkdir(parents=True,exist_ok=True)
    shutil.copy2(paths["adapter"],runtime/"_local_benchmark"/"pbrain_adapter.py"); shutil.copy2(paths["ai"],runtime/"assignment1"/"gomoku_ai.py")
    runtime_adapter=runtime/"_local_benchmark"/"pbrain_adapter.py"
    out=a.output_dir.resolve(); games=[]; failures=[]
    metadata={"started_utc":datetime.now(timezone.utc).isoformat(),"board_size":n,"win_length":k,"rule":cfg["rule"],"time_control":cfg["time_control"],"time_limit_seconds_per_move":cfg["time_limit_seconds_per_move"],"seed":seed,"opening_count":10,"opening_config_sha256":digest(CONFIG_PATH),"opening_set_sha256":cfg["opening_set_sha256"],"opening_generation":cfg["opening_generation"],"engine_versions":cfg["opponents"],"configs":a.configs,"opponents":a.opponents,"pairing":"ten single-opening invocations per group; each -games 2 -repeat pair swaps engine colors","inputs_sha256":{key:digest(val) for key,val in paths.items() if val.is_file()},"commands":[]}
    state_path=out/"summary.json"
    if a.resume:
        if not state_path.is_file(): raise SystemExit("--resume requires an existing summary.json")
        old=json.loads(state_path.read_text(encoding="utf-8")); oldmeta=old.get("metadata",{})
        keys=("board_size","win_length","rule","time_control","time_limit_seconds_per_move","seed","opening_count","opening_config_sha256","opening_set_sha256","opening_generation","engine_versions","configs","opponents","inputs_sha256")
        changed=[key for key in keys if oldmeta.get(key)!=metadata.get(key)]
        if changed: raise SystemExit("cannot resume with changed inputs: "+", ".join(changed))
        metadata=oldmeta; metadata["resumed_utc"]=datetime.now(timezone.utc).isoformat()
        metadata.setdefault("commands",[]); games=old.get("games",[]); failures=old.get("failed_attempts",[])
    elif state_path.is_file():
        old=json.loads(state_path.read_text(encoding="utf-8"))
        if old.get("games") or old.get("failed_attempts"):
            raise SystemExit("output directory already contains a run; use --resume or choose a new directory")
    reports(out,games,failures,metadata)
    if a.initialize_only:
        print(f"initialized {out}; seed={seed}; openings={len(openings)}")
        return 0
    completed={}
    for g in games: completed.setdefault((g.get("group"),g.get("opening_id")),[]).append(g)
    for pair, pair_games in completed.items():
        if len(pair_games)!=2 or {g.get("ai_color") for g in pair_games}!={"black","white"}:
            raise SystemExit(f"existing completed pair is inconsistent: {pair}")
    selected = list(enumerate(openings, 1))
    if a.opening_ids:
        bad = [i for i in a.opening_ids if not 1 <= i <= len(openings)]
        if bad: raise SystemExit(f"opening IDs out of range: {bad}")
        selected = [(i, openings[i-1]) for i in a.opening_ids]
    rc=0
    for config in a.configs:
      for opponent in a.opponents:
        oppname="Pela79" if opponent=="pela" else "Rapfi04301"; rival=paths[opponent]; group=f"{config}_{oppname}"
        for oid,opening in selected:
          if (group,oid) in completed:
            print(f"SKIP {group} opening {oid:02d}: already complete",flush=True)
            continue
          input_open=runtime/"openings"/f"opening_{oid:02d}.pos"; input_open.write_text(opening+"\n",encoding="ascii")
          success=False
          for attempt in (1,2):
            attempt_name=f"opening_{oid:02d}_attempt{attempt}"; work=runtime/"runs"/group/attempt_name; work.mkdir(parents=True,exist_ok=True)
            sgf=work/"games.sgf"; msg=work/"games.msg"; stdout=work/"stdout.log"
            ai_cmd=f"cmd={paths['python'].as_posix()} {runtime_adapter.as_posix()} --config {config}"; rival_cmd=f"cmd={rival.as_posix()}"
            argv=[str(paths["manager"]),"-debug","-boardsize",str(n),"-rule",str(cfg["rule"]),"-rounds","1","-games","2","-repeat","-openings",f"file={input_open.as_posix()}","type=pos",f"srand={seed}","-sgf",sgf.as_posix(),"-msg",msg.as_posix(),"-engine",ai_cmd,"name="+config,"tc="+cfg["time_control"],"-engine",rival_cmd,"name="+oppname,"tc="+cfg["time_control"]]
            (work/"command.json").write_text(json.dumps(argv,indent=2)+"\n",encoding="utf-8"); metadata["commands"].append({"group":group,"opening_id":oid,"attempt":attempt,"argv":argv})
            fault=""
            try:
              with stdout.open("w",encoding="utf-8",errors="replace") as stream:
                result=subprocess.run(argv,cwd=runtime,stdout=stream,stderr=subprocess.STDOUT,timeout=a.pair_timeout,check=False)
              if result.returncode: fault=f"manager exit {result.returncode}"
            except subprocess.TimeoutExpired: fault=f"pair watchdog {a.pair_timeout}s"
            mgr=runtime/"c-gomoku-cli.1.log"
            if mgr.is_file(): shutil.copy2(mgr,work/"manager.log")
            txt=stdout.read_text(encoding="utf-8",errors="replace") if stdout.exists() else ""
            sgfs=records(sgf) if sgf.exists() else []
            if not fault and re.search(r"illegal OPENING|Can not apply openning|timeout at|engine .* (?:timeout|crashed)|crashed",txt,re.I): fault="manager reported illegal opening, timeout, or crash"
            if not fault and len(sgfs)!=2: fault=f"expected 2 SGF records, got {len(sgfs)}"
            decoded=[]
            if not fault:
              try:
                decoded=[decode(r,config,oppname,oid,opening) for r in sgfs]
                if {g["ai_color"] for g in decoded}!={"black","white"}: raise ValueError("pair did not swap AI colors")
              except ValueError as exc: fault=str(exc)
            relative=Path("raw")/group/attempt_name; dest=out/relative; dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists(): shutil.rmtree(dest)
            shutil.copytree(work,dest)
            if fault:
              failures.append({"group":group,"opening_id":oid,"attempt":attempt,"reason":fault,"raw_dir":relative.as_posix()}); reports(out,games,failures,metadata)
              print(("RETRY" if attempt==1 else "FAIL")+f" {group} opening {oid:02d}: {fault}",flush=True)
              if attempt==2: rc=2
              continue
            for gi,g in enumerate(decoded,1):
              g.update({"group":group,"config":config,"opponent":oppname,"game_in_pair":gi,"seed":seed,"raw_dir":relative.as_posix()}); games.append(g)
            success=True; completed[(group,oid)]=games[-2:]; reports(out,games,failures,metadata)
            print(f"DONE {group} opening {oid:02d}: 2 valid games; group total {sum(x['group']==group for x in games)}",flush=True)
            break
          if not success: rc=2; break
        if rc: break
      if rc: break
    metadata["finished_utc"]=datetime.now(timezone.utc).isoformat(); reports(out,games,failures,metadata)
    print(f"RESULTS {out}; valid_games={len(games)}; failed_attempts={len(failures)}",flush=True)
    return rc

if __name__=="__main__": raise SystemExit(main())
