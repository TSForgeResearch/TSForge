# Components

The parts a model is built from. You normally choose them by name in a config, as the [Components guide](../guides/components.md) shows. To write a new one, see [Add your own](../guides/add-your-own.md).

## Tokenizer

::: tsforge.tokenizers.patch.Patching

## Input layer

::: tsforge.input_layers.linear_proj.LinearProjectionLayer

## Encoders

::: tsforge.encoders.tst_encoder.TSTEncoder

::: tsforge.encoders.rnn_encoder.RNNEncoder

::: tsforge.encoders.lstm_encoder.LSTMEncoder

::: tsforge.encoders.cnn_encoder.CNNEncoder

## Output layer

::: tsforge.output_layers.linear_proj.LinearProjectionLayer

## Normalization

::: tsforge.scalers.torch_scalers.Scaler

## Forecast date sampling

::: tsforge.dataloaders._forking_sequences.ForkingSequences
