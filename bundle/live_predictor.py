"""
live_predictor.py  -  live-update GNN-GRU predictor (Colombo Fort -> Rambukkana, up direction)

Extends delay_predictor.DelayPredictor (S1-only model) with the live-update model ("all trains" version):
when a train's actual delay is reported at a main station, the forecasts for the remaining stations are updated,
and earlier trains use their latest main-station report to rebuild the line state.

trains = list of dicts in Colombo Fort departure order:
  {'train_no': '1162', 's1_delay': 2.0, 's1_actual_min': 892,
   'updates': {15: 7.0, 20: 9.0}}      # optional: stop_sequence -> reported departure delay (main stations only)
"""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from delay_predictor import DelayPredictor, DelayModel, N_ST

MAIN_STOPS = [9, 15, 20, 26, 34]           # S9 Ragama, S15 Gampaha, S20 Veyangoda, S26 Mirigama, S34 Polgahawela


class LiveDelayModel(DelayModel):
    def __init__(self, cfg, n_node_feat=3):
        super().__init__(cfg, n_node_feat)
        self.cell = nn.GRUCell(cfg['hidden'] + 1 + 2, cfg['hidden'])

    def forward(self, x, e, t, cal, edge_index, obs, flag):
        B, S_, _ = x.shape
        emb = self.embed(x, e, edge_index)
        h = torch.tanh(self.ctx(torch.cat([t, cal], 1) if self.use_cal else t))
        outs = [torch.zeros(B, device=x.device)]
        for k in range(1, S_):
            h = self.cell(torch.cat([emb[:, k], e[:, k - 1], obs[:, k:k + 1], flag[:, k:k + 1]], 1), h)
            outs.append(self.head(self.drop(h)).squeeze(1))
        return torch.stack(outs, 1)


class LivePredictor(DelayPredictor):
    def __init__(self, bundle_dir):
        super().__init__(bundle_dir)
        with open(f'{bundle_dir}/live_config.json') as f:
            self.live_info = json.load(f)
        self.live_model = LiveDelayModel(self.live_info['config'])
        self.live_model.load_state_dict(torch.load(f'{bundle_dir}/live_model.pt', map_location='cpu'))
        self.live_model.eval()
        self.main_stops = self.live_info.get('main_stops', MAIN_STOPS)

    def latest_update(self, train):
        """(stop_sequence, delay) of the train's latest main-station report, or None."""
        ups = {int(k): float(v) for k, v in (train.get('updates') or {}).items() if int(k) in self.main_stops}
        if not ups:
            return None
        k = max(ups)
        return k, ups[k]

    def live_line_state(self, trains, i, t_now):
        """Node features [trains here, their largest delay] at time t_now. Each earlier train uses its latest
        main-station report made before t_now (else its S1 delay); its position is estimated by carry-forward."""
        out = np.zeros((N_ST, 2))
        for c in trains[:i]:
            sd = self.sched_all(c['train_no'])
            delay, last = c['s1_delay'], 0
            for k, dly in sorted({int(a): float(b) for a, b in (c.get('updates') or {}).items()}.items()):
                m = k - 1
                if k in self.main_stops and not np.isnan(sd[m]) and sd[m] + dly <= t_now:
                    delay, last = dly, m
            c_t = sd + delay
            valid = ~np.isnan(c_t)
            lk = np.where(valid)[0].max()
            if c_t[lk] <= t_now:                                   # already finished
                continue
            passed = np.where(valid & (c_t <= t_now))[0]
            k = max(passed.max() if len(passed) else 0, last)
            out[k, 1] = max(out[k, 1], delay) if out[k, 0] > 0 else delay
            out[k, 0] += 1
        return out

    @torch.no_grad()
    def predict_train_live(self, date, trains, i, update=None):
        """Forecast for train i using a live report. update = (stop_sequence, delay); default = latest report.
        Falls back to the S1-only model when there is no report."""
        update = update or self.latest_update(trains[i])
        if update is None:
            p = self.predict_train(date, trains, i); p['source'] = 'S1 model'
            return p
        k_u, y_u = int(update[0]), float(update[1])
        u = k_u - 1
        x, e, t, cal = self.features(date, trains, i)          # hist feature and train/calendar features as S1
        t_now = self.sched_all(trains[i]['train_no'])[u] + y_u
        x[:, :2] = self.live_line_state(trains, i, t_now)
        xs, es, ts = self.scale(x, e, t)
        ys = self.sc['y_scale']
        obs = np.zeros(N_ST, 'float32'); flag = np.zeros(N_ST, 'float32')
        obs[u + 1:] = y_u / ys; flag[u + 1:] = 1.0
        f32 = lambda a: torch.tensor(np.asarray(a)[None], dtype=torch.float32)
        out = self.live_model(f32(xs), f32(es), f32(ts), f32(cal), self.edge_index, f32(obs), f32(flag))[0].numpy() * ys
        g = self.timetable[trains[i]['train_no']]
        rows = []
        for r in g.itertuples():
            k = int(r.stop_sequence)
            if k == 1:
                delay, src = trains[i]['s1_delay'], 'reported'
            elif k == k_u:
                delay, src = y_u, 'reported'
            elif k < k_u:
                delay, src = np.nan, 'passed'
            else:
                delay, src = float(out[k - 1]), 'live model'
            rows.append({'stop_sequence': k, 'station': r.station, 'sched_min': r.sched_departure_min,
                         'pred_delay': None if np.isnan(delay) else round(delay, 1),
                         'expected_min': None if np.isnan(delay) else round(r.sched_departure_min + delay, 1),
                         'source': src})
        return pd.DataFrame(rows)

    def predict_day_live(self, date, trains):
        out = []
        for i in range(len(trains)):
            p = self.predict_train_live(date, trains, i); p.insert(0, 'train_no', trains[i]['train_no']); out.append(p)
        return pd.concat(out, ignore_index=True)
