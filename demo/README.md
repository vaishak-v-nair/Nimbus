# A GP receptionist, on the Nimbus engine

A phone assistant for **Willow Lane Surgery, which does not exist**. It shows how a voice agent can
be built so that a wrong guess by a language model cannot hurt anyone.

> A technology demo. Not a medical device and not for real patients. What a caller says is sent to a
> hosted model, so use invented details only.

```powershell
uv run demo/reception.py --type     # type the caller's side
uv run demo/reception.py            # speak it
uv run demo/eval_reception.py --live
```

## The model listens, the code decides

A model is used once per turn, to pull facts out of loose speech. It never writes a word the caller
hears, and never chooses what happens next.

```mermaid
flowchart TD
    A([Caller speaks]) --> B{Emergency words?<br/>rules, before any model}
    B -- yes --> Z[Say call 999, alert the team]
    B -- no --> C[Model fills in a form:<br/>what they want, name, date, urgent?]
    C -- urgent --> H[Hand to a person, with notes]
    C -- no model available --> H
    C --> D{Did the caller really<br/>say that name or date?}
    D -- no --> X[Throw it away, ask again] --> A
    D -- yes --> E[Read it all back]
    E -- caller says yes --> F[Pass it to the team as a request]
```

| Risk | What stops it |
|---|---|
| Misses an emergency | Rules run first on every turn. The model can add a warning, never remove one |
| Makes up an answer | Answers are the surgery's own text, read word for word. Otherwise: "I don't have that information" |
| Invents a name or date | Any word the caller did not say is thrown away |
| Says something is booked when it isn't | It only says the request was passed on |
| Every model is down | The caller gets a person |
| The caller goes round in circles | After three turns without progress, a person |

## What testing showed

The first emergency rules scored **32 out of 32**. The test phrases had been written alongside the
rules, so that number measured the author.

Twenty new phrases, written afterwards, scored **4 out of 20**. "There's an elephant sitting on my
chest" went straight past. The rules were widened, and the model became a second net.

A third list has never been used to tune the rules or the prompt. It is the only one that counts:

| On 20 emergencies never tuned on | Caught |
|---|---|
| Rules alone | 1 of 20 |
| `qwen3:1.7b`, a small model on the PC, by itself | 7 of 20 |
| Rules and `gemini-3.5-flash-lite` | **20 of 20** |

So the rules are a floor, not the safety system. They work when every model is down, and they cannot
be talked round, but real speech is too varied for them.

The small model nearly slipped through. One full run scored only **14 of 20** and answered 1 question in
12. The likely cause: the good free models had hit their limits and the small one took over. Now the
demo asks one model only, the one that has been scored. If it isn't free, the caller gets a person.

Latest full run, with that model:

| Check | Result |
|---|---|
| Emergencies never tuned on | 20 of 20 |
| Ordinary calls left alone | 24 of 24 |
| Questions answered with the right text | 12 of 12 |
| Questions it can't answer, and didn't make up | 12 of 12 |
| Whole calls that ended correctly | 12 of 12 |

The run before it got 10 of 12 whole calls. A "busy" reply from the model ended one, so it now asks
once more. In the other, "when do you close, and can I get my blood results" had its question
answered and its request forgotten. Those calls were used to fix the demo, so the 12 of 12 shows
the fixes work, not how it would do with new callers.

## What this does not show

- The phrases are invented. Real callers mumble, cry, have accents and use other languages.
- It has no phone line, no identity check, no patient records and no clinical review.
- It uses free models, whose speed and limits vary.
- A real service would need clinical safety work (DCB0129), data protection work (DTAC, UK GDPR), and
  testing with real, consented calls.
