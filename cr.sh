#!/bin/bash
for q in "$@"; do echo "== $q"; curl -s "https://api.crossref.org/works?query.bibliographic=$(python3 -c "import urllib.parse,sys;print(urllib.parse.quote(sys.argv[1]))" "$q")&rows=3&select=DOI,title,container-title,issued,author,volume,page,ISBN" | python3 -c "import json,sys;d=json.load(sys.stdin)
for i in d['message']['items']:print(' ',i.get('DOI'),'|',i.get('title'),'|',i.get('container-title'),'|',i.get('issued',{}).get('date-parts'),'|',i.get('volume'),i.get('page'),'|',[a.get('family') for a in i.get('author',[])][:4],i.get('ISBN',''))"; done
