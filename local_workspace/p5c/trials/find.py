import torch,json
torch.manual_seed(505)
a=torch.stack([torch.rand((1,6),device='cuda:0')[0,:2] for _ in range(500)]).cpu()*.2-.1
with open('diagnostics/cup_v5_eval.jsonl') as f:
 next(f)
 for r in map(json.loads,f):
  t=r['sm_log'][0][8:]
  ids=[int((a+torch.tensor(base)-torch.tensor(t[j:j+2])).abs().sum(1).argmin()) for j,base in [(0,[8.90,6.48]),(3,[9.10,6.48])]]
  print(r['attempt'],ids, (a[ids[0]]+torch.tensor([8.90,6.48])-torch.tensor(t[:2])).abs().max().item())
