from gensim.models import KeyedVectors

model = KeyedVectors.load_word2vec_format('cbow.txt', binary=False)
model.save('cbow.kv')