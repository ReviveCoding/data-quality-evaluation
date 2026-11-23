from features import *
for n in (10,100):
    v='random_label1' if n==10 else 'noisy_label';y=human(n)[v].astype('int64')
    raw=np.load(V1/f'r18_{n}.npy',mmap_mode='r')[:50000];wide=np.load(V1/f'wide_{n}.npy',mmap_mode='r')[:50000]
    proj=np.random.default_rng(71).normal(0,1/np.sqrt(512),(wide.shape[1],512)).astype('float32');wx=wide@proj
    fold=np.load(V1/f'diag_{n}_{v}.npz')['fold'].copy();d=np.load(CACHE/f'v2_{n}.npz')
    exact=np.load(V1/f'groups{n}.npy')[:50000];lookup=dict(zip(exact[d['ids']],d['fold']));fold=np.array([lookup[g] for g in exact])
    s,hi=fold_scores(raw,wx,y,fold,n,export=n);assert np.array_equal(summarize(s,hi,y)['c'][d['ids']],d['c'])
