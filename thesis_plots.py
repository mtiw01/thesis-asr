# AI generated code for plots
"""Run from thesis-asr. Requires matplotlib. Use --help for input options.
Each CSV row should be one unique evaluation unit per model and condition.
Use --glob to select a single family of reports, never totals plus components.
For unrecognised headers, edit ALIASES. Input transcripts must already be
normalised by the project. No stopword or n-gram filtering is applied here.
"""
import argparse, csv, re, math
from pathlib import Path
from collections import defaultdict
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ALIASES = dict(model='model model_name model_id asr_model checkpoint',
    unit='lecture lecture_id file filename file_name audio_file audio_path id utterance_id segment_id',
    s='s sub substitutions substitution', d='d del deletions deletion',
    i='i ins insertions insertion', n='n ref_words num_ref_words reference_words reference_word_count n_ref',
    h='h hits correct', wer='wer word_error_rate wer_percent wer_pct',
    ref='reference ref reference_text ground_truth', hyp='hypothesis hyp prediction transcription predicted_text')
labels=['Baseline','Fine-tuned','Baseline + boosting','Fine-tuned + boosting']
colors=['#496584','#008673','#bc6916','#805598']

def key(s):
    return re.sub('[^a-z0-9]+','_',s.lower()).strip('_')

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        line=f.readline()
        f.seek(0)
        data=csv.DictReader(f,delimiter=max(',;\t',key=line.count))
        fields={key(c):c for c in data.fieldnames or []}
        cols={k:next((fields[a] for a in v.split() if a in fields),None)
              for k,v in ALIASES.items()}
        for number,row in enumerate(data,2):
            yield {k:row[c].strip() for k,c in cols.items() if c and row.get(c)!=None},number

def score(r,args):
    if all(k in r for k in 'sdi') and ('n' in r or 'h' in r):
        s,d,i=[int(r[k]) for k in 'sdi']
        n=int(r['n']) if 'n' in r else int(r['h'])+s+d
        if min(s,d,i,n-s-d)<0: raise ValueError('invalid counts')
        return s+d+i,n
    if 'ref' in r and 'hyp' in r:
        from jiwer import process_words
        a=process_words(r['ref'],r['hyp'])
        return a.substitutions+a.deletions+a.insertions,len(r['ref'].split())
    if 'wer' in r:
        w=r['wer']
        if not w.endswith('%') and not args.scale:
            raise ValueError('Specify --scale percent or --scale fraction for numeric WER')
        rate=float(w.rstrip('%'))/(100 if w.endswith('%') or args.scale=='percent' else 1)
        if not math.isfinite(rate) or rate<0: raise ValueError('invalid WER')
        if args.average=='corpus' and 'n' not in r:
            raise ValueError('Corpus WER needs reference lengths or counts. For one overall WER per model use --average reported')
        n=int(r['n']) if 'n' in r else 1
        return rate*n,n
    raise ValueError('Expected edit counts, aligned transcript pairs or WER. Check ALIASES.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--words',type=int,default=20)
    p.add_argument('--ngram',type=int,default=2)
    p.add_argument('--glob',default='**/*.csv',help='Relative to each evaluation folder')
    p.add_argument('--inspect',action='store_true',help='List files and headers only')
    p.add_argument('--scale',choices=['fraction','percent'])
    p.add_argument('--average',choices=['corpus','macro','reported'],default='corpus',
                   help='Pooled edits / reference words, mean row WER, or one overall row')
    p.add_argument('--model-from',choices=['column','parent','stem'],default='column')
    p.add_argument('--unit-from',choices=['column','stem'],default='column')
    a=p.parse_args()
    base=a.root/'outputs'
    boost=base/f'word_boosting_words{a.words}_ngram{a.ngram}'
    folders=[base/'baseline_evaluation',base/'training_evaluation',
             boost/'baseline_word_boosting_evaluation',boost/'training_word_boosting_evaluation']
    groups=defaultdict(dict)
    for j,folder in enumerate(folders):
        paths=sorted(folder.glob(a.glob))
        if not paths: print('No matches:',folder)
        for path in paths:
            print(path, end=' ')
            with path.open(encoding='utf-8-sig') as f: print(f.readline().strip())
            if a.inspect: continue
            for r,line in read(path):
                try:
                    m={'column':r.get('model'),'parent':path.parent.name,'stem':path.stem}[a.model_from]
                    if not m: raise ValueError('Missing model. Try --model-from parent or stem')
                    u=path.stem if a.unit_from=='stem' else r.get('unit','')
                    if u in groups[m,j]: raise ValueError('Duplicate or missing unit ID. Check --glob and ALIASES')
                    e,n=score(r,a)
                    if n<=0: raise ValueError('Expected positive reference length')
                    groups[m,j][u]=(e,n)
                except ValueError as exc: raise SystemExit(f'{path} line {line}: {exc}')
    if a.inspect: return
    if not groups: raise SystemExit('No data. Run with --inspect')
    out=base/'thesis_figures'/f'words{a.words}_ngram{a.ngram}_{a.average}'
    out.mkdir(parents=True,exist_ok=True)
    scores={}
    models=sorted({m for m,j in groups})
    for (m,j),rows in groups.items():
        if a.average=='reported' and len(rows)!=1: raise SystemExit(f'{m}: expected one row per condition')
        if not next(iter(rows)): print('Warning: no unit ID for',m,labels[j])
        if a.average=='corpus':
            val=sum(e for e,n in rows.values())/sum(n for e,n in rows.values())
        else: val=mean(e/n for e,n in rows.values())
        scores[m,j]=100*val
    first=next(iter(groups.values()))
    for k,rows in groups.items():
        if {u:n for u,(e,n) in rows.items()}!={u:n for u,(e,n) in first.items()}:
            raise SystemExit(f'Unequal evaluation IDs or reference lengths at {k}. Check matched test data.')
    with (out/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['model','condition','rows','wer_percent','reduction_vs_baseline_pp'])
        for (m,j),v in sorted(scores.items()):
            writer.writerow([m,labels[j],len(groups[m,j]),v,scores[m,0]-v if (m,0) in scores else ''])
    for delta in [False,True]:
        values={(m,j):scores[m,0]-v if delta else v for (m,j),v in scores.items()
                if not delta or (j and (m,0) in scores)}
        if not values: continue
        js=sorted({j for m,j in values})
        names=sorted({m for m,j in values})
        fig,ax=plt.subplots(figsize=(7,1.6+len(names)*max(.55,len(js)*.26)),layout='constrained')
        height=.83/len(js)
        for t,j in enumerate(js):
            used=False
            for k,m in enumerate(names):
                y=k+(t-(len(js)-1)/2)*height
                if (m,j) not in values:
                    ax.text(0,y,'  n/a',va='center',fontsize=8)
                    continue
                bars=ax.barh(y,values[m,j],height*.88,color=colors[j],label=None if used else labels[j])
                ax.bar_label(bars,fmt='%+.2f' if delta else '%.2f',padding=3,fontsize=8)
                used=True
        ax.set_yticks(range(len(names)),names,fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('WER reduction from baseline (percentage points)' if delta else 'Word error rate (%)')
        ax.spines[['top','right','left']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#dedede')
        ax.axvline(0,color='#555555',lw=.8)
        ax.margins(x=.23,y=.04)
        ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False,fontsize=8)
        for ext in ['pdf','png']:
            fig.savefig(out/(('reduction' if delta else 'wer')+'.'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig)
    print(out)
if __name__=='__main__': main()
