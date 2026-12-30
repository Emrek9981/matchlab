import unittest
from datetime import date, datetime, timezone, timedelta
from unittest.mock import patch
import numpy as np
from engine.model import Match, Form, chronological_features, GoalModel, result_probs, reweight_scores, summarize_matrix, metrics, blend_weights
from engine.data import safe_score, openfootball, current_issues, norm, official
from engine.build import historic_records

class EngineTests(unittest.TestCase):
    def test_same_date_no_leakage(self):
        d=date(2025,8,1)
        a=Match(d,"a","b",4,0,2025)
        b=Match(d,"a","c",0,1,2025)
        next_m=Match(d+timedelta(days=1),"a","b",None,None,2025)
        rows,_=chronological_features([a,b,next_m])
        self.assertEqual(rows[0][1][0],rows[1][1][0])
        self.assertNotEqual(rows[0][1][0],rows[2][1][0])
        changed=Match(d,"a","b",0,4,2025)
        alt,_=chronological_features([changed,b,next_m])
        np.testing.assert_allclose(alt[1][1],rows[1][1])
    def test_dc_and_coherent_scores(self):
        d=date(2022,8,1)
        teams=["a","b","c","d"]
        rng=np.random.default_rng(91)
        matches=[]
        for i in range(200):
            a,b=rng.choice(teams,2,replace=False)
            matches.append(Match(d+timedelta(days=i),str(a),str(b),int(rng.poisson(1.5)),int(rng.poisson(1.1)),2022))
        m=Match(d+timedelta(days=201),"a","b",None,None,2022)
        g=GoalModel(matches,m.date);po,dc=g.matrices(m)
        for mat in [po,dc]:
            self.assertTrue(np.all(mat>=0));self.assertAlmostEqual(mat.sum(),1,places=10)
        p=np.array([.50,.26,.24]);matrix=reweight_scores(dc,p)
        np.testing.assert_allclose(result_probs(matrix),p,atol=1e-10)
        stats=summarize_matrix(matrix)
        self.assertAlmostEqual(sum(stats["probabilities"]),1)
        self.assertEqual(len(stats["top_scores"]),5)
    def test_goal_scenarios(self):
        mat=np.zeros((6,6))
        mat[0,0],mat[3,0],mat[1,3],mat[4,1]=.1,.2,.3,.4
        stats=summarize_matrix(mat)
        np.testing.assert_allclose(stats["blank"],[.1,.3])
        np.testing.assert_allclose(stats["three_plus"],[.6,.3])
        self.assertAlmostEqual(stats["over35"],.7)
        self.assertAlmostEqual(stats["btts"],.7)

    def test_metrics(self):
        r=metrics([[.8,.1,.1],[.1,.2,.7]],[0,2])
        self.assertEqual(r["accuracy"],1.0)
        self.assertLess(r["log_loss"],.3)
    def test_stale_source_blocks(self):
        now=datetime(2026,12,23,12,tzinfo=timezone.utc)
        rows=[Match(date(2026,9,20),"a","b",1,0,2026,status="FINISHED"),
              Match(date(2026,11,1),"b","a",None,None,2026,status="SCHEDULED")]
        self.assertGreaterEqual(len(current_issues(rows,now)),2)
        recent=Match(date(2026,12,22),"a","b",1,0,2026,status="FINISHED")
        upcoming=Match(date(2026,12,25),"b","a",None,None,2026,status="SCHEDULED")
        self.assertEqual(current_issues([recent,upcoming],now),[])
    def test_source_empty_score_list(self):
        payload={"matches":[{"date":"2026-09-01","team1":"Arsenal FC","team2":"Chelsea FC","score":{"ft":[2,1]}},
                           {"date":"2026-10-01","team1":"Chelsea FC","team2":"Arsenal FC","score":[]}]}
        with patch("engine.data.get_json",return_value=payload):
            data=openfootball("en.1",2026,None)
        self.assertTrue(data[0].finished);self.assertFalse(data[1].finished)
    def test_official_api_parser(self):
        payload={"matches":[{"utcDate":"2026-12-20T16:00:00Z","homeTeam":{"name":"Arsenal FC"},"awayTeam":{"name":"Chelsea FC"},"status":"FINISHED","score":{"fullTime":{"home":1,"away":2}}},
                            {"utcDate":"2026-12-26T16:00:00Z","homeTeam":{"name":"Chelsea FC"},"awayTeam":{"name":"Arsenal FC"},"status":"TIMED","score":{"fullTime":{"home":None,"away":None}}}]}
        with patch("engine.data.get_json",return_value=payload):
            data=official("PL",2026,"test")
        self.assertEqual(data[0].outcome,2);self.assertFalse(data[1].finished)
        self.assertEqual(data[1].kickoff,"2026-12-26T16:00:00+00:00")
    def test_invalid_score(self):
        for x in [[-1,2],["1",2],[True,1],None]:self.assertEqual(safe_score(x),(None,None))
    def test_history_replay_representation(self):
        m=Match(date(2025,5,1),"a","b",2,1,2024,"A","B")
        dc=np.ones((3,3))/9
        r=historic_records([({"a":np.array([.6,.2,.2])},m,dc,None)],["a"],[1.0])[0]
        self.assertEqual(r["actual"],[2,1]);self.assertEqual(r["season"],2024)
        self.assertAlmostEqual(sum(r["probabilities"]),1.0)
        np.testing.assert_allclose(r["probabilities"],[.6,.2,.2])
    def test_championship_regular_only(self):
        ms=[{"round":"Regular, Matchday 1","date":"2025-01-01","team1":"A","team2":"B","score":{"ft":[1,0]}},
            {"round":"Finals, Semifinals","date":"2025-05-01","team1":"A","team2":"B","score":{"ft":[0,1]}}]
        ms.append(dict(ms[0],round=None,stage="Playoffs"))
        with patch("engine.data.get_json",return_value={"matches":ms}):self.assertEqual(len(openfootball("en.2",2024,None)),1)
    def test_weights(self):
        rows=[]
        for i in range(12):
            m=Match(date(2024,1,1),"a","b",1,0,2023)
            rows.append(({"good":[.9,.05,.05],"bad":[.1,.4,.5]},m,None,None))
        w=blend_weights(rows,["good","bad"])
        self.assertGreater(w[0],.99);self.assertAlmostEqual(w.sum(),1)

if __name__=="__main__": unittest.main()
