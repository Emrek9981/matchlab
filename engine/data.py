"""Licensed data adapters; strict validation, no scraping and no credentials in outputs."""
import json, os, re, time, unicodedata
from collections import deque
from datetime import datetime, date, timezone
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError
from pathlib import Path
from zoneinfo import ZoneInfo
from .model import Match
TR=ZoneInfo("Europe/Istanbul")
LEAGUES={
 "PL":("Premier League","en.1","İngiltere"),
 "BL1":("Bundesliga","de.1","Almanya"),
 "PD":("La Liga","es.1","İspanya"),
 "SA":("Serie A","it.1","İtalya"),
 "FL1":("Ligue 1","fr.1","Fransa"),
 "PPL":("Primeira Liga","pt.1","Portekiz"),
 "DED":("Eredivisie","nl.1","Hollanda"),
 "ELC":("Championship","en.2","İngiltere"),
}
BASE="https://raw.githubusercontent.com/openfootball/football.json/master"
# Explicit stable aliases only. Do not fuzzy-join different clubs.
ALIASES={
 "man united":"manchester united","man city":"manchester city",
 "wolves":"wolverhampton wanderers","wolverhampton":"wolverhampton wanderers",
 "brighton hove":"brighton hove albion","brighton":"brighton hove albion",
 "newcastle":"newcastle united","nottingham":"nottingham forest","nottm forest":"nottingham forest",
 "west ham":"west ham united","tottenham":"tottenham hotspur","bournemouth":"bournemouth",
 "paris saint germain":"paris saint germain","psg":"paris saint germain",
 "bayern munich":"bayern munchen","bayern":"bayern munchen",
 "bor dortmund":"borussia dortmund","dortmund":"borussia dortmund",
 "bayer leverkusen":"bayer 04 leverkusen","leverkusen":"bayer 04 leverkusen",
 "inter":"internazionale milano","internazionale":"internazionale milano","inter milan":"internazionale milano",
 "milan":"milan","ac milan":"milan","roma":"roma",
}
def norm(raw):
    s=unicodedata.normalize("NFKD",raw.lower()).encode("ascii","ignore").decode()
    s=re.sub(r"[^a-z0-9 ]"," ",s)
    s=" ".join(w for w in s.split() if w not in {"fc","afc","cf","ac","sc","sv","vfb","vfl","ud","cd","ca","as","ss","us","cfc","sco","ogc","rc","rcd","sd","real","calcio"} or w=="real")
    return ALIASES.get(s,s)

_official_calls=deque()
def throttle_official():
    # Free API: 10 requests per 60 seconds, including retries.
    while _official_calls and time.monotonic()-_official_calls[0]>=61: _official_calls.popleft()
    if len(_official_calls)>=10:
        time.sleep(max(0,61-(time.monotonic()-_official_calls[0])))
        while _official_calls and time.monotonic()-_official_calls[0]>=61: _official_calls.popleft()
    _official_calls.append(time.monotonic())

def get_json(url,token=None,cache=None):
    if cache is not None and cache.is_file(): return json.loads(cache.read_text())
    request=Request(url,headers={"User-Agent":"FootballResearchEngine/1.0",**({"X-Auth-Token":token} if token else {})})
    last=None
    for i in range(3):
        try:
            if token: throttle_official()
            with urlopen(request,timeout=25) as res:
                obj=json.load(res)
            if cache is not None:
                cache.parent.mkdir(parents=True,exist_ok=True);cache.write_text(json.dumps(obj))
            return obj
        except HTTPError as e:
            last=e
            if e.code not in (429,500,502,503,504):raise
        except (TimeoutError,URLError) as e: last=e
        time.sleep(2**i)
    raise last

def safe_score(x):
    if not isinstance(x,list) or len(x)!=2:return None,None
    if any(isinstance(v,bool) or not isinstance(v,int) or not 0<=v<=30 for v in x):return None,None
    return x[0],x[1]

def validate(rows):
    """Duplicates and normalized names that collide within a season are rejected."""
    seen=set();names={}
    for m in rows:
        for key,label in [(m.home,m.home_name),(m.away,m.away_name)]:
            if not key:raise ValueError("Boş takım ismi.")
            k=(m.season,key)
            if k in names and names[k]!=label:
                raise ValueError(f"Aynı sezon içinde çakışan takım adları: {names[k]} / {label}")
            names[k]=label
        pair=(m.season,m.home,m.away)
        if pair in seen:raise ValueError(f"Tekrarlanan karşılaşma: {m.home_name} - {m.away_name}")
        if m.home==m.away:raise ValueError("Takım kendisiyle eşleşmiş.")
        seen.add(pair)
    return sorted(rows,key=lambda m:(m.date,m.home,m.away))

def openfootball(code,year,cache_dir):
    season=f"{year}-{str(year+1)[-2:]}"
    obj=get_json(f"{BASE}/{season}/{code}.json",cache=cache_dir/f"{season}_{code}.json" if cache_dir else None)
    rows=[]
    for item in obj["matches"]:
        if code=="en.2" and re.search(r"play.?off|semi.?final|final",str(item.get("round",""))+" "+str(item.get("stage","")),re.I):continue
        day=date.fromisoformat(item["date"]);h=item["team1"];a=item["team2"]
        score=item.get("score")
        gh,ga=safe_score(score.get("ft") if isinstance(score,dict) else score)
        rows.append(Match(day,norm(h),norm(a),gh,ga,year,h,a,None,"FINISHED" if gh is not None else "SCHEDULED","OpenFootball"))
    return validate(rows)

def official(code,year,token):
    obj=get_json(f"https://api.football-data.org/v4/competitions/{code}/matches?season={year}",token)
    if "matches" not in obj:raise ValueError("API maç listesi dönmedi.")
    rows=[]
    for item in obj["matches"]:
        if code=="ELC" and item.get("stage") not in {None,"REGULAR_SEASON","LEAGUE_STAGE"}:continue
        kick=datetime.fromisoformat(item["utcDate"].replace("Z","+00:00"))
        day=kick.astimezone(TR).date()
        h=item["homeTeam"].get("name");a=item["awayTeam"].get("name")
        if not h or not a:continue
        status=item["status"]
        ft=item.get("score",{}).get("fullTime",{})
        gh,ga=safe_score([ft.get("home"),ft.get("away")]) if status=="FINISHED" else (None,None)
        rows.append(Match(day,norm(h),norm(a),gh,ga,year,h,a,kick.isoformat(),status,"football-data.org"))
    if not rows:raise ValueError("API boş maç listesi döndürdü.")
    return validate(rows)

def current_issues(rows, now):
    today=now.astimezone(TR).date()
    done=[m for m in rows if m.finished and m.date<=today]
    overdue=[m for m in rows if m.date<today and (today-m.date).days>2 and not m.finished and m.status not in {"POSTPONED","CANCELLED","SUSPENDED","AWARDED"}]
    issues=[]
    if not done:issues.append("Bu sezon doğrulanmış sonuç yok.")
    if overdue:issues.append(f"{len(overdue)} geçmiş fikstürün sonucu eksik (2 günden eski).")
    if done and (today-max(m.date for m in done)).days>28:
        # Also guard against long inactivity when the fixture list has no complete schedule.
        issues.append("Son doğrulanmış maç 28 günden daha eski.")
    if any(m.finished and m.date>today for m in rows):issues.append("Gelecek tarihli sonuç bulundu.")
    return issues

def load_league(code,year,now,cache_dir=None,token=None):
    name,slug,country=LEAGUES[code]
    seasons={};warnings=[];sources={}
    historical_cache=Path(cache_dir) if cache_dir else None
    for y in range(year-6,year+1):
        try:
            # Never use a persistent local cache for current season.
            rows=openfootball(slug,y,historical_cache if y<year else None)
            seasons[y]=rows;sources[y]="OpenFootball"
        except Exception as e:
            warnings.append(f"{y}/{y+1} OpenFootball kaynağı alınamadı ({type(e).__name__}).")
    if token:
        for y in (year-1,year):
            try:
                rows=official(code,y,token)
                if y<year and y in seasons:
                    old=len([m for m in seasons[y] if m.finished])
                    if sum(m.finished for m in rows)<old:
                        warnings.append(f"{y}/{y+1} API geçmiş verisi daha eksik; açık veri korundu.");continue
                seasons[y]=rows;sources[y]="football-data.org"
            except Exception as e:
                # Never print request headers or secrets.
                warnings.append(f"{y}/{y+1} football-data.org alınamadı ({type(e).__name__}{' '+str(e.code) if isinstance(e,HTTPError) else ''}).")
    current=seasons.get(year,[])
    issues=current_issues(current,now)
    if not current:issues.append("Güncel fikstür bulunamadı.")
    history=[m for y,ms in seasons.items() for m in ms if m.finished and m.date<now.astimezone(TR).date()]
    coverage={str(y):{"finished":sum(m.finished for m in ms),"fixtures":len(ms),"source":sources[y]} for y,ms in seasons.items()}
    return history,current,issues,warnings,coverage
