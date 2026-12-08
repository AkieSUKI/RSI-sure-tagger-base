"""Physical allocations for the formal experiment's eight logical training replicas."""
LOGICAL_WORLD=8


def nodes_from_receipt(meta):
    nodes=meta.get('nodes',2)
    if nodes not in (1,2) or meta.get('gpus_per_node',4)!=4:
        raise ValueError('invalid training allocation')
    if nodes==1 and meta.get('formal_physical_cards')!=4:
        raise ValueError('single-node training requires explicit formal four-card selection')
    return nodes


def rank_directory(root,rank,world):
    # A partial 8-rank Dev/refresh SQLite shard is not a valid 4-rank shard.
    return root/('gang_four' if world==4 else 'gang')/f'rank{rank}'


def logical_pairs(indices,step,rank,world,schedule):
    if len(indices)!=16 or world not in (4,8) or not 0<=rank<world:
        raise ValueError('expected sixteen examples across four or eight physical ranks')
    for old_rank in range(rank,LOGICAL_WORLD,world):
        logical=(old_rank-step)%LOGICAL_WORLD if schedule=='rotate_pairs_v1' else old_rank
        yield logical,(indices[logical],indices[15-logical])


class LogicalBuffers:
    """Retain each virtual replica's mutable adapter buffers between optimizer steps."""
    def __init__(self,backend,world):
        self.enabled=world==4
        self.buffers=[buf for name,buf in backend.model.named_buffers()
                      if self.enabled and name.startswith(tuple(backend.prefixes))]
        self.values={}
        self.reset()
    def reset(self):
        self.initial=[buf.detach().clone() for buf in self.buffers]
        self.values.clear()
    def activate(self,logical):
        for actual,saved in zip(self.buffers,self.values.get(logical,self.initial)):
            actual.copy_(saved)
    def remember(self,logical):
        if self.buffers:
            self.values[logical]=[buf.detach().clone() for buf in self.buffers]
