from common import *

import re
def clean(text,r,mode='sure'):
 if r['dataset']!='spgispeech' or mode=='off':return text
 if mode=='sure' and not (r.get('multi_speaker') is False and r.get('speaker_overlap') is False and (r.get('dnsmos_sig') or 0)>=3 and r.get('any_external_noise') is False):return text
 # Remove a discourse marker in edited financial speech, preserve direct questions and object clauses.
 return re.sub(r"(?<!do )(?<!did )(?<!if )\byou know\b(?!\s+(?:that|what|how|when|who|whether|where|why|the|him|them|it)\b)[, ]*","",text,flags=re.I).strip()
