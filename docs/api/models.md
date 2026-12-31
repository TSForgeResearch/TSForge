# Models

Each model runs a series through its tokenizer, input layer, encoder, decoder and output layer. The config picks the [component](components.md) for each stage. Model settings live in `configs/model/`.

```python
from tsforge.models.transformer import Transformer
from tsforge.models.rnn import RNN
from tsforge.models.cnn import CNN
```

::: tsforge.models.transformer.Transformer

::: tsforge.models.rnn.RNN

::: tsforge.models.cnn.CNN

## Base class

::: tsforge.common._base_model.BaseModel
    options:
      members: [forward, fit, predict, load_weights]
