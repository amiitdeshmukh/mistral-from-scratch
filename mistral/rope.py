import torch

def get_speeds(head_dim, theta):
    two_i=torch.arange(0, head_dim, step=2)
    return 1/(theta**(two_i/head_dim))

    # head_dim = 128
    #      │  arange(0, 128, step=2)
    #      ▼
    # two_i         [ 0,      2,        4,        ...  126      ]   64 numbers
    #      │  each ÷ head_dim (128)
    #      ▼
    # fraction      [ 0,      0.015625, 0.03125,  ...  0.984375 ]   64 numbers
    #      │  theta (10000) raised to each one
    #      ▼
    # divisor       [ 1,      1.155,    1.334,    ...  8660     ]   64 numbers
    #      │  1 ÷ each one
    #      ▼
    # speeds        [ 1,      0.866,    0.750,    ...  0.000115 ]   64 numbers  ← returned



def get_angle(seq_length, head_dim, theta):
    positions= torch.arange(seq_length)
    speed=get_speeds(head_dim, theta)
    angels= torch.outer(positions,speed)                   # torch.outer stands the first list up as a column:
    return angels

    # seq_length = 4,  head_dim = 128,  theta = 10000.0
    #
    # seq_length = 4
    #      │  arange(4)
    #      ▼
    # positions     [ 0, 1, 2, 3 ]                                    shape (4,)
    #
    # head_dim, theta
    #      │  get_speeds(128, 10000.0)
    #      ▼
    # speed         [ 1,      0.8660,  0.7499,  ...  0.000115 ]       shape (64,)
    #
    #      │  outer: every position × every speed
    #      ▼
    #                 pair 0  pair 1   pair 2   ...  pair 63
    # angles        [[ 0,      0,       0,       ...  0        ],     <s>  (0 × speed)
    #                [ 1,      0.8660,  0.7499,  ...  0.000115 ],     dog  (1 × speed)
    #                [ 2,      1.7319,  1.4998,  ...  0.000231 ],     saw  (2 × speed)
    #                [ 3,      2.5979,  2.2497,  ...  0.000346 ]]     dog  (3 × speed)
    #                                                  shape (4, 64)   ← returned




def rotate(x, angles):                       # x is Q or K, but one head of it at a time:
    out = torch.empty_like(x)                # blank matrix, same shape as x
    words, numbers = x.shape                 # for a head: 4 words, 128 numbers

    for word in range(words):                # 0->4 
        for pair in range(numbers //2):      # 0->64
            a= x[word, 2*pair]
            b= x[word, 2*pair+1]
            angle= angles[word, pair]

            out[word, 2*pair]    = a*torch.cos(angle) - b*torch.sin(angle)
            out[word, 2*pair+1]  = a*torch.sin(angle) + b*torch.cos(angle)
    return out