"""Build static, deployable predictions and genuine historical evaluation."""
import argparse, os, json, sys, traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from .data import load_league, LEAGUES, TR
from .model import *
import numpy as np

def historic_records(records,names,weights):
    """Only validation weights from an earlier season are used for these records."""
    result=[]
    for p,m,dc,_ in records:
        combined=normalize(sum(w*p[k] for k,w in zip(names,weights)))
        stats=summarize_matrix(reweight_scores(dc,combined))
        result.append({"season":m.season,"date":m.date.isoformat(),"home":m.home_name or m.home,"away":m.away_name or m.away,
                       "actual":[m.hg,m.ag],"probabilities":stats["probabilities"],"expected_home":stats["expected_home"],
                       "expected_away":stats["expected_away"],"top_scores":stats["top_scores"]})
    return result

def build_one(code,year,now,cache,token,use_catboost):
    name,_,country=LEAGUES[code]
    history,current,issues,warnings,coverage=load_league(code,year,now,cache,token)
    current_finished=[m for m in current if m.finished and m.date<=now.astimezone(TR).date()]
    output={"code":code,"name":name,"country":country,"data_issues":issues,"warnings":warnings,"coverage":coverage,
       "last_result":max([m.date.isoformat() for m in current_finished],default=None),
       "current_source":current[0].source if current else None,"predictions":[],"evaluation":None,"historical":[]}
    if len(history)<250:
        output["data_issues"].append("Model için yetersiz geçmiş maç.");return output
    rows,form=chronological_features(history)
    val=backtest(rows,year-3,use_catboost)
    test=backtest(rows,year-2,use_catboost)
    if len(val)<120 or len(test)<120:
        output["data_issues"].append("Ayrı doğrulama ve test sezonları yetersiz.");return output
    names=list(val[0][0])
    weights=blend_weights(val,names)
    output["evaluation"]={"validation_season":f"{year-3}/{year-2}","test_season":f"{year-2}/{year-1}",
       "weights":{k:float(w) for k,w in zip(names,weights)},"validation":eval_records(val,names,weights),
       "test":eval_records(test,names,weights)}
    # Historical replay starts after the separate validation season. All recorded
    # model fits and team-form features use strictly earlier data.
    for replay_year in (year-2,year-1,year):
        rec=test if replay_year==year-2 else backtest(rows,replay_year,use_catboost)
        output["historical"].extend(historic_records(rec,names,weights))
    if issues:return output
    today=now.astimezone(TR).date()
    form.start_season(year)
    goal=GoalModel(history,today);cls=fit_classifiers(rows,use_catboost)
    for m in current:
        if m.finished or m.status not in {"TIMED","SCHEDULED"} or not(today<=m.date<=today+timedelta(days=10)):continue
        if m.kickoff:
            if datetime.fromisoformat(m.kickoff)<=now:continue
        elif m.date<=today: continue # source only has verified day, not UTC instant
        # Require prior history for both sides; promoted teams with no data are not guessed.
        if min(form.n[m.home],form.n[m.away])<5:
            warnings.append(f"{m.home_name} – {m.away_name}: takım geçmişi yetersiz; tahmin verilmedi.");continue
        p,dc=candidates(goal,cls,m,form.features(m))
        combined=normalize(sum(w*p[k] for k,w in zip(names,weights)))
        matrix=reweight_scores(dc,combined)
        stats=summarize_matrix(matrix)
        def team(t,venue):
            recent=list(form.records[t])[-6:]
            venue_games=[r for r in form.records[t] if r[4]==venue][-8:]
            return {"elo":round(form.elo[t]),"form_points":float(np.mean([r[2] for r in recent])) if recent else None,
                    "recent_n":len(recent),"venue_n":len(venue_games),
                    "venue_goals_for":float(np.mean([r[0] for r in venue_games])) if venue_games else None,
                    "venue_goals_against":float(np.mean([r[1] for r in venue_games])) if venue_games else None}
        output["predictions"].append({"date":m.date.isoformat(),"kickoff":m.kickoff,"home":m.home_name,"away":m.away_name,
          "home_stats":team(m.home,True),"away_stats":team(m.away,False),"models":{k:v.tolist() for k,v in p.items()},**stats})
    return output

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",default="site/data.json");parser.add_argument("--cache",default=".cache")
    parser.add_argument("--leagues",nargs="+",choices=list(LEAGUES),default=list(LEAGUES))
    parser.add_argument("--no-catboost",action="store_true");parser.add_argument("--as-of",help="ISO date/time for reproducible historical run")
    args=parser.parse_args()
    now=datetime.fromisoformat(args.as_of.replace("Z","+00:00")) if args.as_of else datetime.now(timezone.utc)
    if now.tzinfo is None:now=now.replace(tzinfo=timezone.utc)
    local=now.astimezone(TR);year=local.year if local.month>=7 else local.year-1
    token=os.environ.get("FOOTBALL_DATA_TOKEN")
    report={"version":"2.0.0","generated_at":now.isoformat(),"season":f"{year}/{year+1}","api_configured":bool(token),
      "model_scope":"Maç sonuçları, gol sayıları, Elo, son 6 maç, saha ayrımı ve dinlenme. Şut bazlı xG/xGA, doğrulanmış sakatlık ve taktiksel veriler dahil değildir.",
      "catboost_enabled":bool(CatBoostClassifier and not args.no_catboost),"leagues":[]}
    for code in args.leagues:
        print(f"Building {code}...",flush=True)
        try:
            result=build_one(code,year,now,args.cache,token,not args.no_catboost)
            print(f" {code}: test={result['evaluation']['test']['ensemble']['n'] if result['evaluation'] else 0}, predictions={len(result['predictions'])}, issues={result['data_issues']}",flush=True)
        except Exception as e:
            print(f" {code}: {type(e).__name__}: {e}",flush=True)
            traceback.print_exc()
            result={"code":code,"name":LEAGUES[code][0],"country":LEAGUES[code][2],"data_issues":[f"Veri veya model hatası ({type(e).__name__})."],"warnings":[],"coverage":{},"predictions":[],"evaluation":None,"last_result":None,"current_source":None}
        report["leagues"].append(result)
    if not any(x["evaluation"] for x in report["leagues"]):
        # Do not silently publish a total model failure.
        raise SystemExit("Hiçbir lig için başarıyla doğrulanmış model bulunamadı.")
    path=Path(args.out);path.parent.mkdir(parents=True,exist_ok=True)
    history_dir=path.parent/"history";history_dir.mkdir(exist_ok=True)
    for entry in report["leagues"]:
        rows=entry.pop("historical",[])
        entry["history_count"]=len(rows)
        (history_dir/(entry["code"]+".json")).write_text(json.dumps(rows,ensure_ascii=False,separators=(",",":"),allow_nan=False),encoding="utf-8")
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8");tmp.replace(path)

if __name__=="__main__":main()
