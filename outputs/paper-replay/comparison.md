| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference |
| --- | --- | --- | --- | --- | --- |
| model | N(A,hit) | counts | 3 | 3 | 0 |
| model | T(A,hit,B) | model | 2/3 | 0.6666666666666666 | 0 |
| model | R(A,hit,B) | model | 0 | 0.0 | 0 |
| model | T(A,hit,END) | model | 1/3 | 0.3333333333333333 | 0 |
| model | R(A,hit,END) | model | -1 | -1.0 | 0 |
| model | N(B,stick) | counts | 2 | 2 | 0 |
| model | T(B,stick,END) | model | 1 | 1.0 | 0 |
| model | R(B,stick,END) | model | 0 | 0.0 | 0 |
| model | N(C,hit) | counts | 1 | 1 | 0 |
| model | T(C,hit,D) | model | 1 | 1.0 | 0 |
| model | R(C,hit,D) | model | 0 | 0.0 | 0 |
| model | N(D,hit) | counts | 1 | 1 | 0 |
| model | T(D,hit,E) | model | 1 | 1.0 | 0 |
| model | R(D,hit,E) | model | 0 | 0.0 | 0 |
| model | N(E,stick) | counts | 1 | 1 | 0 |
| model | T(E,stick,END) | model | 1 | 1.0 | 0 |
| model | R(E,stick,END) | model | 0 | 0.0 | 0 |
| model | V1(A) | sweep 1 | -1/3 | -0.3333333333333333 | 0 |
| model | V1(B) | sweep 1 | 0 | 0.0 | 0 |
| model | V1(C) | sweep 1 | 0 | 0.0 | 0 |
| model | V1(D) | sweep 1 | 0 | 0.0 | 0 |
| model | V1(E) | sweep 1 | 0 | 0.0 | 0 |
| model | V2(A) | sweep 2 | -1/3 | -0.3333333333333333 | 0 |
| model | V2(B) | sweep 2 | 0 | 0.0 | 0 |
| model | V2(C) | sweep 2 | 0 | 0.0 | 0 |
| model | V2(D) | sweep 2 | 0 | 0.0 | 0 |
| model | V2(E) | sweep 2 | 0 | 0.0 | 0 |
| MC | G1 return(A) | game 1 | 1 | 1.0 | 0 |
| MC | G1 return(B) | game 1 | 1 | 1.0 | 0 |
| MC | G2 return(A) | game 2 | -1 | -1.0 | 0 |
| MC | G3 return(C) | game 3 | 0 | 0.0 | 0 |
| MC | G3 return(D) | game 3 | 0 | 0.0 | 0 |
| MC | G3 return(E) | game 3 | 0 | 0.0 | 0 |
| MC | G4 return(A) | game 4 | -1 | -1.0 | 0 |
| MC | G4 return(B) | game 4 | -1 | -1.0 | 0 |
| MC | n(A) | count | 3 | 3 | 0 |
| MC | V(A) | average | -1/3 | -0.3333333333333333 | 0 |
| MC | n(B) | count | 2 | 2 | 0 |
| MC | V(B) | average | 0 | 0.0 | 0 |
| MC | n(C) | count | 1 | 1 | 0 |
| MC | V(C) | average | 0 | 0.0 | 0 |
| MC | n(D) | count | 1 | 1 | 0 |
| MC | V(D) | average | 0 | 0.0 | 0 |
| MC | n(E) | count | 1 | 1 | 0 |
| MC | V(E) | average | 0 | 0.0 | 0 |
| TD | update 1: V(A) new | pass 1, game 1 | 0 | 0.0 | 0 |
| TD | update 2: V(B) new | pass 1, game 1 | 0.1 | 0.1 | 0 |
| TD | update 3: V(A) new | pass 1, game 2 | -0.1 | -0.1 | 0 |
| TD | update 4: V(C) new | pass 1, game 3 | 0 | 0.0 | 0 |
| TD | update 5: V(D) new | pass 1, game 3 | 0 | 0.0 | 0 |
| TD | update 6: V(E) new | pass 1, game 3 | 0 | 0.0 | 0 |
| TD | update 7: V(A) new | pass 1, game 4 | -0.08 | -0.08 | 0 |
| TD | update 8: V(B) new | pass 1, game 4 | -0.01 | -0.010000000000000009 | -8.67e-18 |
| TD | update 9: V(A) new | pass 2, game 1 | -0.073 | -0.07300000000000001 | -1.39e-17 |
| TD | update 10: V(B) new | pass 2, game 1 | 0.091 | 0.091 | 0 |
| TD | update 11: V(A) new | pass 2, game 2 | -0.1657 | -0.16570000000000001 | -2.78e-17 |
| TD | update 12: V(C) new | pass 2, game 3 | 0 | 0.0 | 0 |
| TD | update 13: V(D) new | pass 2, game 3 | 0 | 0.0 | 0 |
| TD | update 14: V(E) new | pass 2, game 3 | 0 | 0.0 | 0 |
| TD | update 15: V(A) new | pass 2, game 4 | -0.14003 | -0.14003000000000002 | -2.78e-17 |
| TD | update 16: V(B) new | pass 2, game 4 | -0.0181 | -0.018100000000000005 | -3.47e-18 |
| TD | final V(A) | after pass 2 | -0.14003 | -0.14003000000000002 | -2.78e-17 |
| TD | final V(B) | after pass 2 | -0.0181 | -0.018100000000000005 | -3.47e-18 |
| TD | final V(C) | after pass 2 | 0 | 0.0 | 0 |
| TD | final V(D) | after pass 2 | 0 | 0.0 | 0 |
| TD | final V(E) | after pass 2 | 0 | 0.0 | 0 |
| Q | update 1: Q(A,hit) new | pass 1, game 1 | 0 | 0.0 | 0 |
| Q | update 2: Q(B,stick) new | pass 1, game 1 | 0.1 | 0.1 | 0 |
| Q | update 3: Q(A,hit) new | pass 1, game 2 | -0.1 | -0.1 | 0 |
| Q | update 4: Q(C,hit) new | pass 1, game 3 | 0 | 0.0 | 0 |
| Q | update 5: Q(D,hit) new | pass 1, game 3 | 0 | 0.0 | 0 |
| Q | update 6: Q(E,stick) new | pass 1, game 3 | 0 | 0.0 | 0 |
| Q | update 7: Q(A,hit) new | pass 1, game 4 | -0.08 | -0.08 | 0 |
| Q | update 8: Q(B,stick) new | pass 1, game 4 | -0.01 | -0.010000000000000009 | -8.67e-18 |
| Q | update 9: Q(A,hit) new | pass 2, game 1 | -0.072 | -0.07200000000000001 | -1.39e-17 |
| Q | update 10: Q(B,stick) new | pass 2, game 1 | 0.091 | 0.091 | 0 |
| Q | update 11: Q(A,hit) new | pass 2, game 2 | -0.1648 | -0.1648 | 0 |
| Q | update 12: Q(C,hit) new | pass 2, game 3 | 0 | 0.0 | 0 |
| Q | update 13: Q(D,hit) new | pass 2, game 3 | 0 | 0.0 | 0 |
| Q | update 14: Q(E,stick) new | pass 2, game 3 | 0 | 0.0 | 0 |
| Q | update 15: Q(A,hit) new | pass 2, game 4 | -0.13922 | -0.13922 | 0 |
| Q | update 16: Q(B,stick) new | pass 2, game 4 | -0.0181 | -0.018100000000000005 | -3.47e-18 |
| Q | final Q(A,stick) | after pass 2 | 0 | 0.0 | 0 |
| Q | final Q(A,hit) | after pass 2 | -0.13922 | -0.13922 | 0 |
| Q | final Q(B,stick) | after pass 2 | -0.0181 | -0.018100000000000005 | -3.47e-18 |
| Q | final Q(B,hit) | after pass 2 | 0 | 0.0 | 0 |
| Q | final Q(C,stick) | after pass 2 | 0 | 0.0 | 0 |
| Q | final Q(C,hit) | after pass 2 | 0 | 0.0 | 0 |
| Q | final Q(D,stick) | after pass 2 | 0 | 0.0 | 0 |
| Q | final Q(D,hit) | after pass 2 | 0 | 0.0 | 0 |
| Q | final Q(E,stick) | after pass 2 | 0 | 0.0 | 0 |
| Q | final Q(E,hit) | after pass 2 | 0 | 0.0 | 0 |
