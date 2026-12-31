"""
delay_predictor.py  -  GNN-GRU train delay predictor (Colombo Fort -> Rambukkana, up direction)

Used by the website backend. Load once, then call predict_day().
Mode: S1 only (the operator enters each train's delay when it leaves Colombo Fort).
"""
import json, math
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, GATConv, GCNConv, SAGEConv


def make_conv(kind, n_in, n_out):
    if kind == 'gatv2': return GATv2Conv(n_in, n_out, heads=2, concat=False, edge_dim=1)
    if kind == 'gat':   return GATConv(n_in, n_out, heads=2, concat=False, edge_dim=1)
    if kind == 'gcn':   return GCNConv(n_in, n_out)
    if kind == 'sage':  return SAGEConv(n_in, n_out)
    raise ValueError(kind)


class DelayModel(nn.Module):
    """Station embeddings (GNN, or a plain MLP when gnn_type='none')
       -> GRU/LSTM along the route (or a per-station head when rnn='none')
       -> delay at each station.
    cfg keys: gnn_type, gnn_layers, rnn, hidden, dropout, calendar"""
    def __init__(self, cfg, n_node_feat=3):
        super().__init__()
        h = cfg['hidden']
        self.gnn_type, self.rnn, self.use_cal = cfg['gnn_type'], cfg['rnn'], cfg['calendar']
        self.drop = nn.Dropout(cfg['dropout'])
        if self.gnn_type == 'none':
            self.node_mlp = nn.Sequential(nn.Linear(n_node_feat, h), nn.ReLU(), nn.Linear(h, h))
        else:
            self.convs = nn.ModuleList([make_conv(self.gnn_type, n_node_feat if i == 0 else h, h)
                                        for i in range(cfg['gnn_layers'])])
        self.ctx = nn.Linear(5 + (4 if self.use_cal else 0), h)
        if self.rnn == 'gru':
            self.cell = nn.GRUCell(h + 1, h)
        elif self.rnn == 'lstm':
            self.cell = nn.LSTMCell(h + 1, h)
        if self.rnn == 'none':
            self.station_head = nn.Sequential(nn.Linear(2 * h + 1, h), nn.ReLU(), nn.Linear(h, 1))
        else:
            self.head = nn.Linear(h, 1)

    def embed(self, x, e, edge_index):
        B, S, F = x.shape
        if self.gnn_type == 'none':
            return self.node_mlp(x)
        offs = (torch.arange(B, device=x.device) * S).repeat_interleave(edge_index.shape[1])
        ei = edge_index.to(x.device).repeat(1, B) + offs
        h = x.reshape(B * S, F)
        for conv in self.convs:
            if self.gnn_type in ('gat', 'gatv2'):
                h = conv(h, ei, edge_attr=e.reshape(-1, 1))
            else:
                h = conv(h, ei)
            h = self.drop(torch.relu(h))
        return h.reshape(B, S, -1)

    def forward(self, x, e, t, cal, edge_index, cum_run=None):
        B, S, _ = x.shape
        emb = self.embed(x, e, edge_index)
        ctx = torch.tanh(self.ctx(torch.cat([t, cal], 1) if self.use_cal else t))
        if self.rnn == 'none':                      # GNN only: one prediction per station
            z = torch.cat([emb, ctx[:, None, :].expand(-1, S, -1), cum_run[..., None]], 2)
            out = self.station_head(self.drop(z)).squeeze(2)
            return torch.cat([torch.zeros(B, 1, device=x.device), out[:, 1:]], 1)
        h, c = ctx, torch.zeros_like(ctx)
        outs = [torch.zeros(B, device=x.device)]
        for k in range(1, S):
            inp = torch.cat([emb[:, k], e[:, k - 1]], 1)
            if self.rnn == 'lstm':
                h, c = self.cell(inp, (h, c))
            else:
                h = self.cell(inp, h)
            outs.append(self.head(self.drop(h)).squeeze(1))
        return torch.stack(outs, 1)


N_ST = 38
TYPES = ['express', 'semi-express', 'slow']


class DelayPredictor:
    def __init__(self, export_dir):
        with open(f'{export_dir}/config.json') as f:
            self.info = json.load(f)
        self.cfg, self.sc = self.info['config'], self.info['scaler']
        self.model = DelayModel(self.cfg)
        self.model.load_state_dict(torch.load(f'{export_dir}/model.pt', map_location='cpu'))
        self.model.eval()
        self.edge_index = torch.tensor([list(range(N_ST - 1)), list(range(1, N_ST))], dtype=torch.long)
        hist = pd.read_csv(f'{export_dir}/hist_station_hour.csv')
        self.hist_sh = {(int(r.stop_sequence), int(r.hour)): r.delay for r in hist.itertuples()}
        hs = pd.read_csv(f'{export_dir}/hist_station.csv')
        self.hist_s = dict(zip(hs.stop_sequence.astype(int), hs.delay))
        self.hist_all = self.info['hist_all']
        self.median_run = np.array(self.info['median_run'])
        self.holidays = set(self.info['holidays'])
        tt = pd.read_csv(f'{export_dir}/timetable.csv', dtype={'train_no': str, 'train_id': str})
        self.timetable = {t: g.sort_values('stop_sequence') for t, g in tt.groupby('train_no')}
        self.stations = pd.read_csv(f'{export_dir}/stations.csv')

    # ---------- helpers ----------
    def sched_all(self, train_no):
        """Scheduled time (minutes) at all 38 stations; straight line for skipped stations, NaN after the last stop."""
        g = self.timetable[train_no]
        st = np.arange(1, N_ST + 1); t = np.full(N_ST, np.nan)
        inside = st <= g.stop_sequence.max()
        t[inside] = np.interp(st[inside], g.stop_sequence, g.sched_departure_min)
        return t

    def hist(self, k, t):
        if not math.isnan(t) and (k, int(t // 60)) in self.hist_sh:
            return self.hist_sh[(k, int(t // 60))]
        return self.hist_s.get(k, self.hist_all)

    def features(self, date, trains, i):
        """Inputs for train i. trains = list of dicts in Colombo Fort departure order:
           {'train_no', 's1_delay', 's1_actual_min'}"""
        d = trains[i]
        sd = self.sched_all(d['train_no'])
        d_time = sd + d['s1_delay']
        t0 = d['s1_actual_min']
        x = np.zeros((N_ST, 3))
        x[:, 2] = [self.hist(k + 1, d_time[k]) for k in range(N_ST)]
        for c in trains[:i]:                                   # trains that left before D
            c_t = self.sched_all(c['train_no']) + c['s1_delay']
            valid = ~np.isnan(c_t)
            last_k = np.where(valid)[0].max()
            if c_t[last_k] <= t0:                              # finished already
                continue
            passed = np.where(valid & (c_t <= t0))[0]
            k = passed.max() if len(passed) else 0
            x[k, 0] += 1
            x[k, 1] = max(x[k, 1], c['s1_delay']) if x[k, 0] > 1 else c['s1_delay']
        run = np.diff(sd); e = np.where(np.isnan(run), self.median_run, run)[:, None]
        ttype = self.timetable[d['train_no']].train_type.iloc[0]
        t = np.array([d['s1_delay']] + [float(ttype == ty) for ty in TYPES]
                     + [self.timetable[d['train_no']].sched_departure_min.iloc[0] / 60.0])
        dt = pd.Timestamp(date); dow = dt.dayofweek
        cal = np.array([math.sin(2 * math.pi * dow / 7), math.cos(2 * math.pi * dow / 7),
                        float(dow >= 5), float(dt.strftime('%Y-%m-%d') in self.holidays)])
        return x, e, t, cal

    def scale(self, x, e, t):
        x = (x - np.array(self.sc['x_mean'])) / np.array(self.sc['x_std'])
        e = (e - self.sc['e_mean']) / self.sc['e_std']
        t = t.copy(); tc = self.sc['t_cols']
        t[tc] = (t[tc] - np.array(self.sc['t_mean'])) / np.array(self.sc['t_std'])
        return x, e, t

    @torch.no_grad()
    def predict_train(self, date, trains, i):
        """Predicted departure delay (minutes) at each station where train i stops."""
        x, e, t, cal = self.features(date, trains, i)
        xs, es, ts = self.scale(x, e, t)
        out = self.model(torch.tensor(xs[None], dtype=torch.float32), torch.tensor(es[None], dtype=torch.float32),
                         torch.tensor(ts[None], dtype=torch.float32), torch.tensor(cal[None], dtype=torch.float32),
                         self.edge_index)[0].numpy() * self.sc['y_scale']
        g = self.timetable[trains[i]['train_no']]
        rows = []
        for r in g.itertuples():
            k = int(r.stop_sequence)
            delay = trains[i]['s1_delay'] if k == 1 else float(out[k - 1])
            rows.append({'stop_sequence': k, 'station': r.station, 'sched_min': r.sched_departure_min,
                         'pred_delay': round(delay, 1), 'expected_min': round(r.sched_departure_min + delay, 1)})
        return pd.DataFrame(rows)

    def predict_day(self, date, trains):
        """Predict every train of the day (in departure order). Returns one table."""
        out = []
        for i in range(len(trains)):
            p = self.predict_train(date, trains, i); p.insert(0, 'train_no', trains[i]['train_no']); out.append(p)
        return pd.concat(out, ignore_index=True)
