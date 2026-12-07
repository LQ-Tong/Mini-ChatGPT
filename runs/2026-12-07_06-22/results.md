# Results: mini GPT trained from scratch

- **Dataset:** tinystories (22.2 M characters, 67 different characters)
- **Model:** 10.8 M parameters, 6 layers, 6 heads, embedding size 384, context 256 characters
- **Training:** 20095 iterations in 2h12m27s on NVIDIA GeForce RTX 4060 Laptop GPU
- **Best validation loss:** 0.5295 at iteration 19578 (random guessing: 4.20)
- **Perplexity:** 1.70 (the model is as unsure as choosing between this many characters)

![Loss curve](loss_curve.png)

## Samples from the best model

**Temperature 0.5**

```
Once upon a time, there was a big dog named Max. Max lived in a small house with a nice family. Max loved to play with his ball and his friends.
One day, Max saw a small bird named Lily. Lily was sad because she lost her ball. Max wanted to help Lily. Max said, "Lily, let's find your ball together." They looked for the ball and found it under a big tree.
They found the ball near a big tree. Max was so happy. He said, "Thank you, Lily! You are a good friend." They played together all day. And Max learned that ev
```

**Temperature 0.8**

```
Once upon a time, in a small town, there was a little boy named Tim. Tim had a big stack of water. He loved to splash in the water all day.
One day, Tim met a new friend, a big dog named Max. Max was a small dog. Max and Tim did not like each other. They wanted to play with a ball. Tim said, "Let's play with my car, Max!" Max smiled and they played together in the big water. They played and had fun.
After a while, mom called them for lunch. She said, "Stop, Tim! You are a tough friend." Tim and Max stopped play
```

**Temperature 1.0**

```
Once upon a time, there was a little girl named Amy. Amy was very independent. She had a box in her room. Amy loved to play outside, but could not find the box. She felt sad and miserable.
One day, Amy's friend Tom saw her playing with the box. He said, "I invite you to play with the bow." Amy was happy and played with the bow. They all became good friends and had fun together.


Once upon a time, there was a little girl named Sue. Sue liked to use a hat as a pale dress. Before she went to the park, she met a t
```
