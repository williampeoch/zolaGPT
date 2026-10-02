from heapq import heappop, heappush


def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids, pair, idx):
    newids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids


def train_bpe(text, target_vocab_size=512):
    ids = list(text.encode("utf-8"))
    merges = {}
    vocab = {i: bytes([i]) for i in range(256)}

    for new_id in range(256, target_vocab_size):
        stats = get_stats(ids)
        if not stats:
            break

        pair = max(stats, key=stats.get)
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id

        left, right = pair
        vocab[new_id] = vocab[left] + vocab[right]

    return merges, vocab, ids


def encode(text, merges):
    ids = list(text.encode("utf-8"))
    size = len(ids)
    if size < 2:
        return ids

    previous = list(range(-1, size - 1))
    following = list(range(1, size)) + [-1]
    queue = []

    def schedule(left, right):
        if left >= 0 and right >= 0:
            rank = merges.get((ids[left], ids[right]))
            if rank is not None:
                heappush(queue, (rank, left, right))

    for left in range(size - 1):
        schedule(left, left + 1)

    # A pair formed by a merge can only have a higher rank than that merge.
    # Equal-rank occurrences therefore merge left to right as in training.
    while queue:
        rank, left, right = heappop(queue)
        if following[left] != right or merges.get((ids[left], ids[right])) != rank:
            continue
        ids[left] = rank
        successor = following[right]
        following[left] = successor
        following[right] = -2
        if successor >= 0:
            previous[successor] = left
        schedule(previous[left], left)
        schedule(left, successor)

    return [token for index, token in enumerate(ids) if following[index] != -2]


def decode(ids, vocab):
    raw_bytes = b"".join(vocab[i] for i in ids)
    return raw_bytes.decode("utf-8", errors="replace")
