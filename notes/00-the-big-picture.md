# Note 0: the big picture

**Changed on 20 December 2026:** the paragraph on the order we build in now matches the new plan, in which the eyes are trained together with the brain in stage 2 instead of last.

This note explains what π1 is and why it is built the way it is. It has no code and needs no background beyond knowing roughly what a language model is. Every later note zooms in on one part of this picture.

The source is the π1 [technical report](https://www.pi.website/download/pi1.pdf) and the team's own posts about it. All the numbers are theirs. Nobody outside the company has reproduced them.

## The problem

A robot policy is a program that looks at camera images and decides how to move the motors. For years the best policies were trained on one task at a time. Show a robot a thousand examples of folding a shirt and it folds shirts. Move the shirt somewhere new or ask for a different fold and it falls apart.

The fix that most labs settled on was to borrow from language models. A vision-language model has read much of the internet and seen billions of captioned pictures. It already knows what a shirt is, what "the red one on the left" means, and that cups go in cupboards. So you take one of these models, bolt a motor-control part onto it, and train the whole thing on robot data. The result is called a vision-language-action model, or VLA.

This works, but it has a weakness. The model's eyes were trained to match pictures with captions. That job rewards knowing what things are. It does not reward knowing exactly where the handle is, how far the gripper is from it, or whether two things are touching. Motor control is added at the very end, to a model that was shaped for a different job.

## The idea behind π1

π1 turns this around. The team did not start from a finished vision-language model. They started from a language model that had only ever read text, and they trained the eyes themselves, from nothing, with robot actions as one of the things the eyes had to learn to predict. They call this "action-native" training. Actions are part of the model's upbringing instead of something added afterwards.

On top of that, they made the model learn four things at once: what to do, what will happen next, why it is doing it, and how good its actions are.

## The parts

### The brain

The centre of the model is a language model with 8 billion parameters. It receives the camera images (turned into a form it can read by the image encoder), the task written in words, and the robot's joint positions. It sees the current view from each camera plus the previous five seconds, one frame per second, so it has a short visual memory.

### The eyes

The image encoder turns a camera frame into a set of numbers the brain can read. In π1 it is trained from scratch on several jobs at once. It has to match images with captions, as usual. It also has to predict the robot's action from the image, find objects and points in the image, and estimate depth and surface shape. The idea is that eyes trained this way keep the fine spatial detail that a robot needs.

### The hands

A separate network produces the actual motion. It outputs an "action chunk", which is a short run of motor commands covering the next moment of movement, all at once. It does this with a method called flow matching: it starts from random numbers and reshapes them, in a few steps, into a sensible motion. Stage 1 is about this method.

This network reads the brain's internal state but its training is not allowed to change the brain. Without that rule, the rough, noisy training signal from motor control tends to damage what the brain already knows. The team calls the rule knowledge insulation.

### The imagination

The same network that produces motion also has to predict what the cameras will see next. It does not predict raw video. A separate, frozen model squeezes video into a much smaller form, and the network predicts that.

Predicting the future forces the model to learn how the world responds to its actions. If you push a cup, it moves. If you let go, it falls. There is far more of this kind of signal in a video than in a list of motor commands.

There is one clever detail. Inside the network, the video part is allowed to look at the action part, but the action part is not allowed to look at the video part. This means the actions never depend on the predicted video. So when the robot is running, the video prediction can be switched off completely and the robot is no slower. The imagination is only a teacher.

### The inner voice

Before the model moves, it writes text to itself, at two speeds.

Every second or two it writes a task-level thought. It describes the scene, checks whether the last step is finished, updates a running plan and a list of where things are, and picks the next small step, such as "open the top drawer".

About four times a second it writes a motion-level thought. This is about the physical situation: what state the object is in, what should happen in the next few seconds, and what each hand should do. One example from the team: to pick up a flat protractor, the model writes that it needs to slide the protractor to the table edge so its rim sticks out, and that the hand should drag it instead of trying to lift it.

The motion network then acts on the latest thought. The team's argument is that the reason for a motion carries over to new situations better than the motion itself. Once the reason is written down, the motion network only has to handle the fine motor detail that is left.

### The judge

A third network looks at the same information and learns to score things. It estimates how well the task is likely to go from the current situation, and how well it is likely to go if a particular action is taken. Comparing the two tells you whether an action was better or worse than usual for that situation.

During training, every action in the data gets a rank from 0 to 1 this way, and the model is told the rank of the action it is learning to copy. So it learns what a poor action looks like and what an excellent one looks like. When the robot runs, you ask for a high rank, and the model produces the kind of action it learned to associate with doing well.

This is how the model can end up better than the demonstrations it learned from. It also means failed attempts are useful data, because they show the model what low-ranked actions look like. The team reports that on shirt folding, raising the requested rank from 0 to 0.9 roughly doubled how many shirts were folded per hour.

## What each part was worth

The team removed parts one at a time and measured how far the robot got through its tasks.

| Version | Short tasks | Long tasks |
|---|---|---|
| Full π1 | 83% | 79% |
| Built on a ready-made vision-language model instead | 73% | 59% |
| No inner voice | 78% | 71% |
| No video prediction in training | 76% | not tested |
| No request for high-ranked actions | 79% | not tested |

Two things stand out. The biggest drop comes from giving up the action-native training, and the drop is much larger on long tasks. The inner voice is second, and again matters more on long tasks.

## What we do not know

The report describes the design clearly but leaves out most of the settings. It does not give the size of the two side networks, how much data was used, how the losses were balanced, how the thinking text was created, or how much computing it took. There is also no test that removes the judge from training altogether. The "no request for high-ranked actions" row only switches it off when the robot runs.

It is also not clear how much of the gain from action-native training comes from the new eyes, and how much comes from being able to mix robot data into every stage of training. Someone asked the team this in public and has not had an answer.

## What this means for our small version

We can copy the design, because every building block is either open or simple to write. We cannot copy the scale. So the honest question for this project is which of these ideas still help when the model and the data are small.

The order we build in follows from that. We start with the part that is best understood (the hands). Then we build the brain and the eyes together in one base model, as π1 did: a language model that has only read text learns to see and act at the same time. Training eyes from nothing would need more data than we have, so ours start from a ready-made image encoder and are fine-tuned with the robot actions. After that we add the parts that are cheap to test (imagination, inner voice, judge).

## Questions worth arguing about

1. If the video prediction is switched off when the robot runs, what exactly did it leave behind in the model that still helps?
2. The inner voice costs time, because the model has to write before it moves. When is that worth it, and when would it make things worse?
3. The judge learns from the same data as the policy. Why doesn't it simply learn that everything in the data is fine?
4. Is "train your own eyes" a real idea, or is it mostly a way of saying "we had enough data to afford it"?
