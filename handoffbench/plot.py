"""Optional static research figure for a completed pilot (pip install -e '.[plots]')."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_dir')
    args=parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path=Path(args.run_dir)
    summary=json.loads((path/'summary.json').read_text())
    manifest=json.loads((path/'manifest.json').read_text())
    run_date=manifest['created_at'][:10]
    tasks=json.loads((path/'tasks.json').read_text())
    has_defect=any(t['state']['task_id']=='HB008' and t['task_version']=='1.0' for t in tasks)
    task_count=len(tasks)
    repeats=manifest['config']['repeats']
    execution_note=('Execution includes the HB008 v1.0 wording-verifier defect.' if has_defect
                    else 'Execution uses the corrected HB008 v1.1 contract.'
                    if any(t['state']['task_id']=='HB008' for t in tasks) else '')
    revision_note=manifest.get('report_note','')
    groups=summary['groups']
    assisted='semantic_evaluation' in summary
    if any(g['format'] in ('prose','guided_prose') for g in groups) and not assisted:
        raise ValueError('Prose comparisons require a shared semantic evaluation; summarize with --evaluation-dir first')
    models=sorted({g['model'] for g in groups})
    fig,axes=plt.subplots(len(models),2,figsize=(12,4*len(models)),squeeze=False)
    styles={'markdown':('#555555','o'),'json':('#0072B2','s'),'yaml':('#D55E00','^'),'prose':('#009E73','D'),'guided_prose':('#AA4499','x')}
    for row,model in enumerate(models):
        for col,(metric,label) in enumerate([(('assisted_semantic_retention' if assisted else 'semantic_retention'),('Model-assisted retention' if assisted else 'Registered-value retention')),('task_success_rate','Exact-match task success')]):
            ax=axes[row,col]
            # Combine exactly coincident series so drawing order cannot hide a format.
            coincident = {}
            for fmt in styles:
                points=sorted([g for g in groups if g['model']==model and g['format']==fmt and g[metric] is not None],key=lambda g:g['hops'])
                if points:
                    signature=tuple((g['hops'],g[metric]*100) for g in points)
                    coincident.setdefault(signature,[]).append(fmt)
            for signature,formats in coincident.items():
                color,marker=styles[formats[0]]
                names={'markdown':'Markdown','json':'JSON','yaml':'YAML','prose':'Freeform prose','guided_prose':'Guided prose'}
                series_label=' = '.join(names[f] for f in formats)
                if len(formats)>3:
                    series_label=' = '.join(names[f] for f in formats[:3])+'\n= '+' = '.join(names[f] for f in formats[3:])
                ax.plot([x for x,y in signature],[y for x,y in signature],
                        label=series_label,color=color,marker=marker,linewidth=1.5)
            ax.set(title=model.replace('openai.','')+' · '+label,xlabel='Handoffs (count)',ylabel=('Retention (%)' if metric in ('semantic_retention','assisted_semantic_retention') else 'Task success (%)'),ylim=(-3,103),xticks=sorted({g['hops'] for g in groups}))
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y',alpha=.2)
            ax.legend(loc='lower left',frameon=False)
    if assisted:
        coverage=summary['semantic_evaluation']
        execution_note=f"Model-assisted, not human-validated; {coverage['scored_states']}/{coverage['evaluated_states']} evaluated states scored."
    title='single-hop smoke test' if len({g['hops'] for g in groups})==1 and task_count<10 else 'AWS Bedrock pilot'
    fig.suptitle('HandoffBench · '+title,fontsize=14)
    fig.text(.07,.015,f'Source: saved pilot responses · {run_date} · {task_count} tasks per condition, {repeats} repeat(s).\nAn equals sign in the legend means identical values at every plotted hop count.\nRetention includes successfully scored states only. {execution_note}\nExecution excludes chains without a scorable response; see the report for end-to-end counts. {revision_note}\nDescriptive results only: no confidence intervals or reproducibility claims.',fontsize=9)
    fig.tight_layout(rect=(0,.19,1,.95))
    fig.savefig(path/'pilot-curves.png',dpi=180)
    fig.savefig(path/'pilot-curves.svg')
    plt.close(fig)


if __name__=='__main__':
    main()
