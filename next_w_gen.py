import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from collections import deque

# Extended Bangla Story Dataset (Humayun Ahmed's Story)
corpus = """
আজকাল মানুষ নানা কারণে দুঃখী।
তাদের মন থেকে সুখ দূরে চলে যায়।
মানুষের সুখের মাঝে অনেক অসুখ থাকে।
আমরা সবাই সুখী হতে চাই।
কিন্তু কখনো কখনো সুখের মাঝে মেঘ ঘনিয়ে আসে।
এমনকি সবার মাঝে কখনো কখনো এক ধরনের শূন্যতা বোধ হয়।
তারপরও জীবনের পথে চলতে থাকি আমরা।
মানুষের জীবনে সুখ-দুঃখ আসবেই।
এমন সময় আসে যখন সুখ মুছে যায়, কিন্তু আবার ফিরে আসে।
মানুষের জীবন অনেক কঠিন, কিন্তু ধৈর্য্য ধরলেই সব কিছু সম্ভব।
সবাই কখনো না কখনো কঠিন সময়ে পড়ে।
কিন্তু সেই কঠিন সময় কাটিয়ে উঠলে জীবনে সত্যিকারের আনন্দ পাওয়া যায়।
যদি তুমি সত্যি প্রয়োজনে কাউকে সাহায্য করতে চাও, তবে সেটা সবার ভালো হবে।
মানুষের সঠিক পথ অনুসরণ করা উচিত, কারণ সেটাই জীবনকে সঠিক দিশা দেয়।
আমরা যদি ভুল পথে চলি, তবে কখনোই সফলতা আসবে না।
একমাত্র সঠিক পথে চললে আমরা সুখী হতে পারি।
যত বড় সমস্যা আসুক না কেন, তা মোকাবেলা করেই সফলতা অর্জন করা সম্ভব।
একটা মানুষ যদি দৃঢ়ভাবে তার লক্ষ্য রাখে, তবে সে কখনো হারবে না।
আমরা যদি একে অপরের প্রতি সদয় হই, তবে সবাই সুখী হতে পারবে।
সুখ আসবে, কিন্তু তা সত্যি পেতে হলে আমাদের নিজেকে পরিবর্তন করতে হবে।
জীবন যাত্রা সহজ নয়, কিন্তু ভালোবাসা ও সহানুভূতি আমাদের জীবনকে সুন্দর করে তোলে।
মানুষের ভালোবাসা ছাড়া জীবন শূন্য।
আমাদের একে অপরকে ভালোবাসতে হবে, তবেই আমাদের পৃথিবী শান্তিপূর্ণ হবে।
একদিন সবাই পরস্পরের প্রতি সহানুভূতি দেখাবে।
এটাই মানবতা, যেটি আমাদের দুনিয়া শান্তিপূর্ণ করতে সাহায্য করবে।
প্রত্যেক মানুষকে তার কাজের ফল ভোগ করতে হবে।
কখনো কখনো আমরা জীবনে এমন কিছু কাজ করি যা আমাদের জন্য ভালো নয়।
কিন্তু সেগুলো আমাদের শিক্ষা দেয় এবং আমাদের আগামী জীবনে ভালো মানুষ হতে সাহায্য করে।
মানুষের জীবনে অনেক কিছুই হারানোর থাকে, কিন্তু কিছু না কিছু পাওয়ারও থাকে।
তবে সবচেয়ে গুরুত্বপূর্ণ হল আমাদের ভালো কাজ করা।
যখন মানুষের মন শান্ত থাকে, তখন তারা জীবনের ছোট ছোট মুহূর্তগুলোও উপভোগ করতে পারে।
এটা বুঝতে হবে যে আমাদের পৃথিবী অনেক বড় এবং আমাদের ছোট ছোট ভুলের জন্য আমাদের দুঃখিত হতে হবে না।
সত্যিকারের সুখ মানে অন্যের ভালো করা এবং নিজের ভালো থাকার চেষ্টা করা।
যে কাজ সবার উপকারে আসে, সেটাই সবচেয়ে ভালো কাজ।
এমনকি পৃথিবীও শান্ত থাকে যখন মানুষ একে অপরকে ভালোবাসে।
আমরা যখন ভালো কাজ করি, তখন আমাদের মন শান্ত থাকে।
আমরা যদি একে অপরকে ভালোবাসি, তবে পৃথিবী অনেক সুন্দর হবে।
তবে জীবনে পরিশ্রমের গুরুত্বও অস্বীকার করা উচিত নয়।
যখন মানুষের অভ্যন্তরীণ শান্তি থাকে, তখন তারা প্রকৃত অর্থে সুখী হয়।
কখনো কখনো আমরা নিজের আত্মবিশ্বাস হারিয়ে ফেলি, কিন্তু সেটি আবার ফিরে পাওয়া যায়।
অথবা আমরা যখন নতুন কিছু শিখতে পারি, তখন মন আরও শান্ত হয়।
বেশিরভাগ মানুষ যখন অন্যের সাহায্য নিয়ে এগিয়ে যায়, তখন তার নিজের জীবনও সহজ হয়ে যায়।
তবে জীবনের উদ্দেশ্য আমাদের নিজেদের ভালো করে থাকা উচিত।
অন্যের সুখে সহযোগিতা করা খুবই গুরুত্বপূর্ণ।
একদিন মানুষ বুঝতে পারবে যে শান্তি ও ভালোবাসার মধ্যেই সবকিছু সুন্দরভাবে চলে।
"""

# Step 1: Tokenize the dataset
tokenizer = Tokenizer()
tokenizer.fit_on_texts([corpus])

# Vocabulary size
vocab_size = len(tokenizer.word_index) + 1

# Convert text to sequences of integers
sequences = tokenizer.texts_to_sequences([corpus])[0]

# Define sequence length (number of words in each input sequence)
sequence_length = 5

# Step 2: Create input-output pairs for training
input_sequences = []
output_words = []

for i in range(sequence_length, len(sequences)):
    input_sequences.append(sequences[i-sequence_length:i])
    output_words.append(sequences[i])

# Pad the input sequences for uniformity
X = np.array(input_sequences)
y = np.array(output_words)

# One-hot encode the output labels
y = tf.keras.utils.to_categorical(y, num_classes=vocab_size)

# Step 3: Build the Simple RNN model
model = tf.keras.Sequential()

# Embedding layer to convert input words to vectors
model.add(tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=50, input_length=sequence_length))

# Simple RNN layer
model.add(tf.keras.layers.SimpleRNN(units=100, return_sequences=False))

# Dense layer for output prediction
model.add(tf.keras.layers.Dense(vocab_size, activation='softmax'))

# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Model summary
model.summary()

# Step 4: Train the model
history = model.fit(X, y, epochs=100, batch_size=32, verbose=1)

# Step 5: Plotting the loss and accuracy graphs

# Plotting the loss
plt.plot(history.history['loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.show()

# Plotting the accuracy
plt.plot(history.history['accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.show()

# Step 6: Word Prediction Function
def predict_next_word(model, tokenizer, input_text, sequence_length):
    # Convert the input text to a sequence of integers
    input_sequence = tokenizer.texts_to_sequences([input_text])[0]
    
    # Pad the input sequence to make it the same length as the training data
    input_sequence = tf.keras.preprocessing.sequence.pad_sequences([input_sequence], maxlen=sequence_length, padding='pre')
    
    # Predict the next word
    predicted_probs = model.predict(input_sequence)
    
    # Find the word with the highest probability
    predicted_word_index = np.argmax(predicted_probs)
    
    # Get the predicted word from the tokenizer's index
    predicted_word = tokenizer.index_word[predicted_word_index]
    
    return predicted_word

# Step 7: Interactive Prediction Box
while True:
    input_text = input("Enter a sentence or phrase (or type 'exit' to quit): ")
    
    if input_text.lower() == 'exit':
        break
    
    predicted_word = predict_next_word(model, tokenizer, input_text, sequence_length)
    print(f"Predicted next word: {predicted_word}")
