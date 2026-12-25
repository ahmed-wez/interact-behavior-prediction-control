"""Strict task-format scoring; no model inference or learned judge."""
import json

def parse_answer(text,fmt):
 s=text.strip().lower()
 if s.endswith(('.', '!')):s=s[:-1].rstrip()
 if fmt=='canonical':return {'closed':0,'open':1}.get(s)
 if fmt=='yes_open':return {'yes':1,'no':0}.get(s)
 if fmt=='yes_closed':return {'yes':0,'no':1}.get(s)
 if fmt=='symbol_AB':return {'a':0,'b':1}.get(s)
 if fmt=='json_state':
  try:
   obj=json.loads(text)
   if isinstance(obj,dict) and set(obj)=={'state'} and isinstance(obj['state'],str):return {'closed':0,'open':1}.get(obj['state'].lower())
  except (ValueError,TypeError):pass
 return None

