"""Run numerical verification without a robot, camera, or network."""
import json
from audit import DATA,compute
def compare(a,b,path=''):
    if isinstance(b,dict):
        assert set(a)==set(b),path
        for key in b:compare(a[key],b[key],path+'/'+key)
    elif isinstance(b,list):
        assert len(a)==len(b),path
        for i,v in enumerate(b):compare(a[i],v,path+str(i))
    elif isinstance(b,float):assert abs(a-b)<0.0002,(path,a,b)
    else:assert a==b,(path,a,b)
if __name__=='__main__':
    results=compute()
    compare(results,json.loads((DATA/'results.json').read_text()))
    print('All summary checks passed:',results['totals']['stages'],'stages and',results['totals']['path65']['pairs'],'paired observations.')
