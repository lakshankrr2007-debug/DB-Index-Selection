"""Convert the supplied TPC-H templates to one fixed, documented PG workload.

The chosen literals are experimental parameters, not inferred database values.
Use your already executed queries_exec instead to reproduce an earlier workload.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import tpch_ga_core as core

PARAMETERS = {
 1:['90'], 2:['15','BRASS','EUROPE'], 3:['BUILDING','1995-03-15'],
 4:['1993-07-01'], 5:['ASIA','1994-01-01'], 6:['1994-01-01','0.06','24'],
 7:['FRANCE','GERMANY'], 8:['BRAZIL','AMERICA','ECONOMY ANODIZED STEEL'],
 9:['green'], 10:['1993-10-01'], 11:['GERMANY','0.0001'],
 12:['MAIL','SHIP','1994-01-01'], 13:['special','requests'],
 14:['1995-09-01'], 15:['1996-01-01'],
 16:['Brand#45','MEDIUM POLISHED','49','14','23','45','19','3','36','9'],
 17:['Brand#23','MED BOX'], 18:['300'],
 19:['Brand#12','Brand#23','Brand#34','1','10','20'],
 20:['forest','1994-01-01','CANADA'], 21:['SAUDI ARABIA'],
 22:['13','31','23','29','30','18','17']}


def convert(source, number, params):
    text = core.strip_sql_comments(source)
    limit = re.search(r'^\s*:n\s+(\d+)\s*$',text,re.MULTILINE)
    text = re.sub(r'^\s*:(?:x|o|n(?:\s+\d+)?)\s*$', '',text,flags=re.MULTILINE)
    if number == 15:
        text = text.replace('revenue:s','revenue')
        match = re.fullmatch(r'\s*create\s+view\s+revenue\s*\((.*?)\)\s+as\s+(.*?);\s*(select\b.*?);\s*drop\s+view\s+revenue\s*;\s*',
                             text,flags=re.IGNORECASE|re.DOTALL)
        if not match:
            raise ValueError('Q15 does not match the uploaded create/select/drop template')
        columns, body, select = match.groups()
        text = f'WITH revenue ({columns}) AS (\n{body}\n)\n{select}'
    def literal(match):
        i = int(match.group(1))-1
        if i < 0 or i >= len(params):
            raise ValueError(f'Q{number}: unknown parameter {match.group(0)}')
        return params[i]
    text = re.sub(r'(?<!:):(\d+)\b',literal,text)
    text = re.sub(r"interval\s+'(\d+)'\s+(day|month|year)s?\b",
                  lambda m: "interval '"+m[1]+' '+m[2]+"'",text,flags=re.IGNORECASE)
    text = re.sub(r'::\s*fixeddecimal\b','::numeric',text,flags=re.IGNORECASE)
    text = text.strip().rstrip(';').strip()
    if limit:
        text += '\nLIMIT '+limit.group(1)
    if re.search(r'(?<!:):(?:\d+|[xons])\b',text):
        raise ValueError(f'Q{number}: unresolved placeholder')
    if ';' in text:
        raise ValueError(f'Q{number}: more than one statement')
    if not text.lower().startswith(('select','with')):
        raise ValueError(f'Q{number}: expected SELECT/WITH')
    return '-- Fixed experimental parameters; see query_parameters.json.\n'+text+';\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=Path(__file__).parent/'query_templates')
    p.add_argument('--output-dir',type=Path,default=Path('queries_ready'))
    p.add_argument('--q11-fraction',type=float,default=.0001,
                   help='Explicit Q11 threshold fraction; choose 0.0001/SF for scale-adjusted validation parameters')
    a = p.parse_args()
    if not 0 < a.q11_fraction < 1:
        p.error('q11-fraction must be between 0 and 1')
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        p.error('output-dir must be new/empty; input files are never overwritten')
    params = {k:v[:] for k,v in PARAMETERS.items()}
    params[11][1] = format(a.q11_fraction,'.15g')
    converted, hashes = {}, {}
    for number in range(1,23):
        path = a.input_dir/f'q{number}.sql'
        raw = path.read_text(encoding='utf-8-sig')
        converted[f'q{number:02d}.sql'] = convert(raw,number,params[number])
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for name,text in converted.items():
        (a.output_dir/name).write_text(text,encoding='utf-8')
    manifest = {'description':'Fixed parameterized workload from user-uploaded templates; not a certified TPC-H benchmark',
                'parameters':params, 'source_sha256':hashes,
                'transformations':['remove :x/:o directives','translate :n to LIMIT',
                                   'substitute documented literals','normalize interval literals',
                                   'Q15 create/drop view to CTE','fixeddecimal cast to numeric if present'],
                'caution':'Not guaranteed to match the earlier screening/run query parameters. Reuse original executable queries to reproduce historical results.'}
    (a.output_dir/'query_parameters.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    loaded = core.load_queries(a.output_dir,False)
    print(f'Prepared {len(loaded)} queries in {a.output_dir.resolve()}. Run database --dry-run next.')

if __name__ == '__main__':
    main()
