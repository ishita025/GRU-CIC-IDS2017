# model.py

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout

def create_gru_model(input_shape, num_classes):
    """
    Create a GRU-based model for intrusion detection.
    This replaces the earlier LSTM model.
    """
    model = Sequential()

    # GRU Layer 1
    model.add(GRU(128, input_shape=input_shape, return_sequences=True))
    model.add(Dropout(0.2))

    # GRU Layer 2
    model.add(GRU(64, return_sequences=False))
    model.add(Dropout(0.2))

    # Dense Layer
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.2))

    # Output Layer
    model.add(Dense(num_classes, activation='softmax'))  # Multi-class (here binary encoded as 2 classes as well)

    # Compile inside (centralized training expects compiled model)
    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model
