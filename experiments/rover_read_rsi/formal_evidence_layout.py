"""Size a formal score allocation to independent uncached work; old plans stay 2x4."""
def dimensions(count):
    if type(count) is not int or count not in (0,1,2,3,4,8):
        raise ValueError(f'invalid evidence card count: {count}')
    return (2,4) if count==8 else ((1,count) if count else (0,0))


def useful_cards(tasks, max_cards=8):
    dimensions(max_cards)
    if max_cards == 0:
        raise ValueError("A GPU scoring request needs a positive card limit")
    return min(max_cards, 8 if tasks>=8 else min(4,tasks))


def cards(plan):
    n=plan.get('physical_cards',8)
    dimensions(n)
    if 'physical_cards' in plan and (len(plan['shards'])!=n or len(plan['task_sha256'])!=n or
           any(type(v) is not int or v<1 for v in plan['shards']) or bool(plan['new_pairs'])!=bool(n)):
        raise ValueError('physical evidence allocation differs from nonempty shards')
    return n
