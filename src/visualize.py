"""Rebuild supplied aggregate evidence or plot a validated raw score CSV."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from town_hall import TOPICS, CITIZEN_PERSONAS, METRICS

ROOT = Path(__file__).resolve().parents[1]
R1, R2, CONTROL = 'Round 1 (Initial)', 'Round 2 (Compromise)', 'Round 2 (Unchanged)'
LABELS = ['Policy support', 'Privacy comfort', 'Perceived safety', 'Institutional trust']
SHORT = {'Privacy_Advocate': 'Privacy advocate', 'Smart_City_Director': 'City director',
         'Family_Resident': 'Family resident', 'Biometric_Vendor': 'Security vendor', 'Young_Tenant': 'Young tenant'}
COLORS = {'Privacy_Advocate': '#D55E00', 'Smart_City_Director': '#0072B2',
          'Family_Resident': '#009E73', 'Biometric_Vendor': '#AA4499', 'Young_Tenant': '#B87800'}
TOPIC_LABELS = ['T1\nResidential entry', 'T2\nPredictive policing', 'T3\nPublic transit',
                'T4\nEmotion cameras', 'T5\nData retention']
NAMES = {v['name']: k for k, v in CITIZEN_PERSONAS.items()}


def validate_data(df):
    required = {'topic_id', 'persona_key', 'round', *METRICS}
    if not required <= set(df.columns):
        raise ValueError(f'Missing columns: {required - set(df.columns)}')
    df = df.copy()
    if 'repeat' not in df: df['repeat'] = 1
    if df.empty or df['repeat'].isna().any(): raise ValueError('Empty data or missing repeat IDs')
    if 'mode' in df and (df['mode'].isna().any() or df['mode'].nunique() != 1 or not df['mode'].isin(['mock', 'live']).all()):
        raise ValueError('Cannot mix missing, mock, or live provenance labels')
    if df.duplicated(['repeat', 'topic_id', 'persona_key', 'round']).any():
        raise ValueError('Duplicate persona/topic/round records')
    for m in METRICS:
        values = pd.to_numeric(df[m], errors='raise')
        if values.isna().any() or not ((values >= 1) & (values <= 10) & (values % 1 == 0)).all():
            raise ValueError(f'Invalid score: {m}')
        df[m] = values
    expected_topics = {t['id'] for t in TOPICS}
    expected_personas = set(CITIZEN_PERSONAS)
    rounds = set(df['round'])
    if rounds not in ({R1, R2}, {R1, R2, CONTROL}): raise ValueError('Unexpected or incomplete rounds')
    for _, rep in df.groupby('repeat'):
        if set(rep.topic_id) != expected_topics: raise ValueError('Each repeat needs all five topics')
        for _, topic in rep.groupby('topic_id'):
            if set(topic['round']) != rounds: raise ValueError('Missing round')
            for _, block in topic.groupby('round'):
                if set(block.persona_key) != expected_personas: raise ValueError('Missing or unknown persona')
    return df


def load_supplied():
    data = ROOT / 'data'
    radar = json.loads((data / 'fig1_radar_convergence_source.json').read_text())
    heat = json.loads((data / 'fig2_support_shift_heatmap_source.json').read_text())[0]
    bars = json.loads((data / 'fig3_polarization_reduction_source.json').read_text())
    summary = json.loads((data / 'supplied_summary.json').read_text())
    profile = {r: {} for r in (1, 2)}
    for trace in radar:
        profile[1 if trace['subplot'] == 'polar' else 2][NAMES[trace['name']]] = trace['r'][:4]
    delta = {NAMES[name]: values for name, values in zip(heat['y'], heat['z'])}
    means = np.array([[row['values'][0] for row in summary if row['round'] == r] for r in (1, 2)])
    spreads = np.array([trace['y'] for trace in bars])
    # Cross-check redundant aggregates without pretending to recover individual observations.
    np.testing.assert_allclose(np.mean(list(delta.values()), axis=0), means[1] - means[0], atol=1e-8)
    for key in profile[1]:
        np.testing.assert_allclose(np.mean(delta[key]), profile[2][key][0] - profile[1][key][0], atol=1e-8)
    for r in (1, 2):
        expected = [row['values'][1] for row in summary if row['round'] == r]
        np.testing.assert_allclose(spreads[r-1], expected, atol=.0051)
        table_metric_means = np.array([row['values'][::2] for row in summary if row['round'] == r]).mean(axis=0)
        np.testing.assert_allclose(np.mean(list(profile[r].values()), axis=0), table_metric_means, atol=1e-8)
    return profile, delta, means, spreads, summary, 'Supplied aggregates | raw CSV and transcripts unavailable'


def load_raw(path, out):
    df = validate_data(pd.read_csv(path))
    profile = {i: {k: group[METRICS].mean().tolist() for k, group in df[df['round'] == r].groupby('persona_key')}
               for i, r in [(1, R1), (2, R2)]}
    paired = df.pivot(index=['repeat', 'topic_id', 'persona_key'], columns='round', values='support')
    paired['support_change'] = paired[R2] - paired[R1]
    if CONTROL in paired:
        paired['unchanged_change'] = paired[CONTROL] - paired[R1]
        paired['change_difference'] = paired['support_change'] - paired['unchanged_change']
    paired.to_csv(out / 'paired_changes.csv')
    topic_ids = [t['id'] for t in TOPICS]
    changes = paired['support_change'].groupby(['persona_key', 'topic_id']).mean().unstack('topic_id')
    delta = {k: changes.loc[k, topic_ids].tolist() for k in CITIZEN_PERSONAS}
    # Compute spread within each five-persona group first; never pool repeats as people.
    stats = df.groupby(['repeat', 'topic_id', 'round'])[METRICS].agg(['mean', 'std'])
    stats.to_csv(out / 'per_repeat_summary.csv')
    summary, means, spreads = [], [], []
    avg = stats.groupby(['topic_id', 'round']).mean()
    for r_num, r in [(1, R1), (2, R2)]:
        means.append([avg.loc[(t, r), ('support', 'mean')] for t in topic_ids])
        spreads.append([avg.loc[(t, r), ('support', 'std')] for t in topic_ids])
        for t in topic_ids:
            summary.append({'topic_id': t, 'round': r_num, 'values': [float(avg.loc[(t, r), (m, a)]) for m in METRICS for a in ['mean', 'std']]})
    n = df['repeat'].nunique()
    provenance = df['mode'].iloc[0].upper() if 'mode' in df else 'LEGACY: provenance not recorded'
    note = f'{provenance} | {n} repeat(s); descriptive LLM scores, not human data'
    return profile, delta, np.array(means), np.array(spreads), summary, note


def export(fig, interactive, name, out, note):
    fig.text(.01, .012, note, fontsize=8, color='#58677b')
    fig.savefig(out / (name + '.png'), dpi=190, facecolor='white')
    fig.savefig(out / (name + '.pdf'), facecolor='white')
    plt.close(fig)
    interactive.update_layout(template='plotly_white', font=dict(family='Arial', size=13),
        margin=dict(l=110, r=50, t=100, b=125), height=620,
        annotations=list(interactive.layout.annotations or []) + [dict(text=note, x=0, y=-.23, xref='paper', yref='paper', showarrow=False, xanchor='left', font=dict(size=11))])
    interactive.write_html(out / (name + '.html'), include_plotlyjs=True, config={'responsive': True, 'displaylogo': False})


def write_table(summary, path, note):
    lines = [r'% Add \usepackage{booktabs} to the preamble.', r'\begin{table}[htbp]', r'\centering\small',
             r'\caption{Descriptive scores by topic and round. Each cell is mean (sample SD, $n=5$ personas). ' +
             ('For repeated runs, both statistics are averaged across runs. ' if 'repeat(s)' in note else 'Values transcribed from supplied summary artifacts. ') +
             r'Synthetic stakeholder ratings, not human survey results.}', r'\label{tab:townhall}',
             r'\begin{tabular}{llrrrr}', r'\toprule',
             r'Topic & Round & Support & Privacy & Safety & Trust \\', r'\midrule']
    for topic in TOPICS:
        for row in sorted([x for x in summary if x['topic_id'] == topic['id']], key=lambda x: x['round']):
            vals = row['values']
            cells = [f'{vals[i]:.2f} ({vals[i+1]:.2f})' for i in range(0, 8, 2)]
            lines.append(topic['id'].split('_')[0] + f" & R{row['round']} & " + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\par\smallskip\raggedright\footnotesize',
              r'T1: residential entry; T2: predictive policing; T3: public transit; T4: emotion cameras; T5: data retention.',
              r'\end{table}']
    if 'MOCK' in note: lines.insert(4, r'\textbf{MOCK TEST DATA: not experimental findings.}\par')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def render(bundle, out):
    profile, delta, means, spreads, summary, note = bundle
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelcolor': '#334155', 'text.color': '#172b45', 'font.size': 10})
    keys = list(CITIZEN_PERSONAS)
    # Preserve the requested radar view, with equal line opacity and a shared legend.
    angles = np.linspace(0, 2*np.pi, 4, endpoint=False).tolist(); angles += angles[:1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.4), subplot_kw={'projection': 'polar'})
    inter = make_subplots(rows=1, cols=2, specs=[[{'type': 'polar'}, {'type': 'polar'}]], subplot_titles=['Original policy', 'Revised policy'])
    for i, ax in enumerate(axes, 1):
        for key in keys:
            vals = list(profile[i][key]); vals += vals[:1]
            ax.plot(angles, vals, color=COLORS[key], lw=2, marker='o', ms=3, label=SHORT[key])
            inter.add_trace(go.Scatterpolar(r=vals, theta=LABELS+LABELS[:1], name=SHORT[key], legendgroup=key,
                showlegend=i == 1, mode='lines+markers', line=dict(color=COLORS[key])), row=1, col=i)
        ax.set_xticks(angles[:-1], ['Support', 'Privacy\ncomfort', 'Perceived\nsafety', 'Institutional\ntrust'])
        ax.set_ylim(0, 10); ax.set_yticks([2, 4, 6, 8, 10]); ax.tick_params(labelsize=9)
        ax.set_title(['Original policy', 'Revised policy'][i-1], pad=25)
    fig.suptitle('Stakeholder score profiles', fontsize=19, fontweight='bold', y=.97)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, bbox_to_anchor=(.5, .06), frameon=False)
    fig.subplots_adjust(left=.09, right=.91, top=.79, bottom=.23, wspace=.5)
    inter.update_polars(radialaxis=dict(range=[0, 10])); inter.update_layout(title='Stakeholder profiles · means across five topics', legend=dict(orientation='h', y=-.08))
    export(fig, inter, 'fig1_radar_convergence', out, note + ' | means across five topics')
    # Symmetric scale and visible values; policy names replace opaque T1–T5-only labels.
    z = np.array([delta[k] for k in keys]); bound = max(1, float(np.max(abs(z))))
    fig, ax = plt.subplots(figsize=(11, 5.8))
    im = ax.imshow(z, cmap='RdBu', vmin=-bound, vmax=bound, aspect='auto')
    ax.set_xticks(range(5), TOPIC_LABELS); ax.set_yticks(range(5), [SHORT[k] for k in keys])
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{z[i,j]:+g}', ha='center', va='center', fontsize=14,
                    color='white' if abs(z[i,j]) > bound*.6 else '#172b45')
    fig.colorbar(im, ax=ax, label='Change in support (score points)', shrink=.85)
    ax.set_title('Who changed their support?', loc='left', fontsize=19, fontweight='bold', pad=23)
    fig.subplots_adjust(left=.18, right=.94, top=.85, bottom=.19)
    inter = go.Figure(go.Heatmap(z=z, x=[s.replace('\n','<br>') for s in TOPIC_LABELS], y=[SHORT[k] for k in keys],
            colorscale='RdBu', zmin=-bound, zmax=bound, text=z, texttemplate='%{text:+.2g}', colorbar=dict(title='Score change')))
    inter.update_layout(title='Support change · revised minus original policy', yaxis=dict(autorange='reversed'))
    export(fig, inter, 'fig2_support_shift_heatmap', out, note)
    fig, ax = plt.subplots(figsize=(11, 5.8)); x=np.arange(5)
    inter = go.Figure()
    for i, (label, color) in enumerate([('Original policy', '#D55E00'), ('Revised policy', '#0072B2')]):
        bars=ax.bar(x + (i-.5)*.34, spreads[i], .34, color=color, label=label)
        ax.bar_label(bars, fmt='%.2f', padding=4, fontsize=10)
        inter.add_trace(go.Bar(x=[s.replace('\n','<br>') for s in TOPIC_LABELS], y=spreads[i], name=label, marker_color=color, text=spreads[i], texttemplate='%{text:.2f}', textposition='outside'))
    ax.set_xticks(x, TOPIC_LABELS); ax.set_ylabel('Sample SD of support across five personas (s)')
    ax.set_ylim(0, max(5, float(spreads.max())+1)); ax.legend(frameon=False)
    ax.set_title('Support-score spread across personas', loc='left', fontsize=19, fontweight='bold', pad=22)
    ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    fig.subplots_adjust(left=.09, right=.97, top=.84, bottom=.19)
    inter.update_layout(title='Support-score spread · descriptive sample SD', barmode='group', yaxis_title='Sample SD (s)', yaxis_range=[0,max(5,float(spreads.max())+1)])
    export(fig, inter, 'fig3_polarization_reduction', out, note + ' | spread is not proof of real-world depolarization')
    # New overview: show average support and change without confusing change with consensus.
    fig, ax = plt.subplots(figsize=(10, 5.8)); inter=go.Figure()
    for j in range(5):
        ax.plot(means[:,j], [j,j], color='#a8b7c8', lw=3)
        ax.text(max(means[:,j])+.2, j, f'{means[1,j]-means[0,j]:+.1f}', va='center', fontsize=11)
        inter.add_trace(go.Scatter(x=means[:,j], y=[TOPIC_LABELS[j].replace('\n',' · ')]*2, mode='lines', line=dict(color='#a8b7c8'), showlegend=False, hoverinfo='skip'))
    for i,(label,color) in enumerate([('Original policy','#D55E00'),('Revised policy','#0072B2')]):
        ax.scatter(means[i],range(5),color=color,s=90,label=label,zorder=3)
        inter.add_trace(go.Scatter(x=means[i],y=[s.replace('\n',' · ') for s in TOPIC_LABELS],mode='markers',name=label,marker=dict(color=color,size=12)))
    ax.set_yticks(range(5),[s.replace('\n',' · ') for s in TOPIC_LABELS]); ax.invert_yaxis(); ax.set_xlim(1,10)
    ax.set_xlabel('Mean support score (1–10)'); ax.grid(axis='x',alpha=.15)
    ax.set_title('Average support rose in the supplied run' if 'Supplied' in note else 'Average support by policy',loc='left',fontsize=18,fontweight='bold',pad=25)
    ax.legend(frameon=False,loc='lower right'); fig.subplots_adjust(left=.25,right=.95,top=.82,bottom=.16)
    inter.update_layout(title='Average support · original and revised policies', xaxis=dict(range=[1,10],title='Mean support (1–10)'), yaxis=dict(autorange='reversed'))
    export(fig,inter,'fig4_support_overview',out,note)
    write_table(summary,out/'overleaf_results_table.tex',note)
    pd.DataFrame({'topic':[t['id'] for t in TOPICS], 'initial_mean':means[0], 'revised_mean':means[1],
                  'mean_change':means[1]-means[0], 'initial_sample_sd':spreads[0], 'revised_sample_sd':spreads[1],
                  'sd_reduction_percent':np.where(spreads[0]>0,100*(spreads[0]-spreads[1])/np.where(spreads[0]>0,spreads[0],np.nan),np.nan)}).to_csv(out/'support_summary.csv',index=False)
    (out/'PROVENANCE.txt').write_text(note+'\nNo p-values or human-population estimates are claimed.\n',encoding='utf-8')
    print(f'Figures and table saved to {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',type=Path,help='Raw scores CSV; omit to rebuild supplied aggregate figures')
    p.add_argument('--output',type=Path,default=ROOT/'figures')
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    if args.csv is not None and args.output.resolve() == (ROOT/'figures').resolve():
        p.error('Choose a separate --output folder for raw or mock data; preserve the supplied results.')
    bundle=load_raw(args.csv,args.output) if args.csv else load_supplied()
    render(bundle,args.output)

if __name__=='__main__': main()
