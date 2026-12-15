from guard import *
import shlex
kind=sys.argv[1];assert re.fullmatch(r'c(0[0-9]|1[0-5])(-r[1-9])?',kind)
job=prefix+kind;req=Path('jobs')/(job+'.request.json')
assert not req.exists() and not Path('jobs/STOP').exists() and time.time()<explore-180
hb=load('jobs/heartbeat.json');assert time.time()-hb['time']<30;os.kill(hb['pid'],0)
assert len(registered())<16 or "-r" in kind
prior=load(B/'submission.json')['command']
cmd=prior[:prior.index('--job')]+['--job',job,'--num-task','1','--gpu-per-task','1','--cpu-per-task','12','--mem-per-task','60G','--enable-rdma','0','--dir',str(W)]
cmd+=['--volume',f'{R}:{R}:ro','--volume',f'{W}:{W}']
cmd+=prior[prior.index('--volume')+2:prior.index('--cmd')]
body=f'cd {W} && export PYTHONDONTWRITEBYTECODE=1 TMPDIR={W}/tmp XDG_CACHE_HOME={W}/cache HF_HOME={W}/cache/hf TRITON_CACHE_DIR={W}/cache/{kind}/triton TORCH_HOME={W}/cache/torch MIOPEN_USER_DB_PATH={W}/cache/{kind}/miopen MIOPEN_CUSTOM_CACHE_DIR={W}/cache/{kind}/miopen && left=$(({int(hard)-300}-$(date +%s))) && test "$left" -gt 0 && test ! -e jobs/STOP && mkdir jobs/{job}.once && exec timeout --kill-after=12s "$left" python3 -B -u code/card.py {kind}'
cmd+=['--cmd','bash -c '+shlex.quote(body)]
save(req,dict(at=now(),command=cmd,deadline=hard,retry=False))
with open('jobs/'+job+'.reply','w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
print(job,r.returncode,now(),flush=True)
assert r.returncode==0 and job in registered().values()
save('jobs/'+job+'.id.json',dict(job=job,id=next(k for k,v in registered().items() if v==job),at=now()))
