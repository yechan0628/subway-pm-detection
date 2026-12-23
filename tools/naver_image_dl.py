"""네이버 이미지 검색 결과에서 실사 사진을 내려받는 보조 스크립트 (데이터 보강용, 예시).

공개 데이터에 부족했던 '유모차·손에 든 보드' 실제 장면을 보강할 때 썼다.
입력 목록(tsv)은 한 줄에 `클래스<TAB>검색어<TAB>원본 이미지 주소` 형식이고,
결과는 <출력폴더>/<클래스>/<해시>.jpg 와 출처 기록(.txt)으로 저장된다.

사용: python naver_image_dl.py list.tsv out_dir

주의: 내려받은 사진의 저작권은 원저작자에게 있다. 이 저장소에는 그렇게 모은 사진을 넣지 않았고,
학습·연구 목적으로만 사용했다.
"""
import sys,os,urllib.parse,urllib.request,hashlib,concurrent.futures as cf,collections
lst,out=sys.argv[1],sys.argv[2]
rows=[l.rstrip('\n').split('\t') for l in open(lst) if l.strip()]
def get(r):
    k,q,u=r; h=hashlib.md5(u.encode()).hexdigest()[:12]; d=f'{out}/{k}'; os.makedirs(d,exist_ok=True); p=f'{d}/{h}.jpg'
    if os.path.exists(p): return 'skip'
    url='https://search.pstatic.net/common/?src='+urllib.parse.quote(u,safe='')+'&type=sc960_832'
    try:
        b=urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0','Referer':'https://search.naver.com/'}),timeout=15).read()
        if len(b)<5000: return 'small'
        open(p,'wb').write(b); open(f'{d}/{h}.txt','w').write(q+'\n'+u+'\n'); return 'ok'
    except Exception: return 'err'
with cf.ThreadPoolExecutor(6) as ex: print(collections.Counter(ex.map(get,rows)))
