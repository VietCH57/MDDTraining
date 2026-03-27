import torch
from torch import nn
from torchaudio import models
import numpy as np

class PhoneCNNStack(nn.Module):
    def __init__(self):
        super().__init__()

        # self.fc = nn.Linear(1024,768)
        self.Conv2d = nn.Conv2d(1, 1, 3, 1, 1)
        self.reLU = nn.ReLU()
        self.drop_out = nn.Dropout(p=0.2)
        self.bn = nn.BatchNorm1d(768)

    def forward(self, x):
        # x = self.fc(x)
        x = self.Conv2d(x)
        x = x.squeeze(0)
        x = torch.t(x)
        x = x.unsqueeze(0)

        x = self.bn(x)
        x = self.reLU(x)
        x = self.drop_out(x)
        x = x.squeeze(0)
        x = torch.t(x)
        x = x.unsqueeze(0)
        return x


class PhoneRNNStack(nn.Module):
    def __init__(self):
        super().__init__()
        self.reLU = nn.ReLU()
        self.drop_out = nn.Dropout(p=0.2)
        self.bn = nn.BatchNorm1d(768)
        self.bilstm = nn.LSTM(input_size=768, hidden_size=384, bidirectional=True)

    def forward(self, x):
        x = self.bilstm(x)
        x = self.bn(x[0].squeeze(0))
        x = self.drop_out(x)

        return x.unsqueeze(0)


class Phonetic_encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.CNN = PhoneCNNStack()
        self.RNN = PhoneRNNStack()

    def forward(self, x):
        x = self.CNN(x)
        x = self.RNN(x)
        return x
    

class AcousticCNNStack1(nn.Module):
    def __init__(self):
        super().__init__()

        self.bn = nn.BatchNorm1d(81)
        self.Conv2d = nn.Conv2d(1, 1, 3, 1, 1)
        self.reLU = nn.ReLU()
        self.drop_out = nn.Dropout(p=0.2)

    def forward(self, x):
        # print(x.shape)
        x = self.Conv2d(x)
        x = x.squeeze(0)
        x = torch.t(x)
        x = x.unsqueeze(0)
        x = self.bn(x)
        x = self.reLU(x)
        x = self.drop_out(x)

        return x


class AcousticCNNStack(nn.Module):
    def __init__(self):
        super().__init__()

        self.bn = nn.BatchNorm1d(81)
        self.Conv2d = nn.Conv2d(1, 1, 3, 1, 1)
        self.reLU = nn.ReLU()
        self.drop_out = nn.Dropout(p=0.2)

    def forward(self, x):
        x = self.Conv2d(x)
        x = self.bn(x)
        x = self.reLU(x)
        x = self.drop_out(x)

        return x


class AcousticRNNStack1(nn.Module):
    def __init__(self):
        super().__init__()

        self.reLU = nn.ReLU()
        self.drop_out = nn.Dropout(p=0.2)
        self.bilstm = nn.LSTM(input_size=81, hidden_size=384, bidirectional=True)
        self.bn = nn.BatchNorm1d(768)

    def forward(self, x):
        x = x.squeeze(0)
        x = torch.t(x)
        x = x.unsqueeze(1)
        x = self.bilstm(x)
        x = self.drop_out(x[0])
        x = x.squeeze(1)
        x = torch.t(x)
        x = x.unsqueeze(0)
        x = self.bn(x)
        return x.unsqueeze(0)


class AcousticRNNStack(nn.Module):
    def __init__(self):
        super().__init__()

        self.reLU = nn.ReLU()
        self.drop_out = nn.Dropout(p=0.2)
        self.bilstm = nn.LSTM(input_size=768, hidden_size=384, bidirectional=True)
        self.bn = nn.BatchNorm1d(768)

    def forward(self, x):
        x = x.squeeze(0).squeeze(0)
        x = torch.t(x)
        x = x.unsqueeze(1)
        x = self.bilstm(x)
        x = self.drop_out(x[0])
        x = x.squeeze(1)
        x = torch.t(x)
        x = x.unsqueeze(0)
        x = self.bn(x)
        return x.unsqueeze(0)


class Acoustic_encoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.CNN1 = AcousticCNNStack1()
        self.CNN = AcousticCNNStack()
        self.RNN = AcousticRNNStack()
        self.RNN1 = AcousticRNNStack1()

    def forward(self, x):
        x = self.CNN1(x)
        x = self.CNN(x)
        x = self.RNN1(x)
        x = self.RNN(x)
        return x
    
class Linguistic_encoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(256, 64)
        self.fc1 = nn.Linear(128, 2304)
        self.bilstm = nn.LSTM(input_size=64, hidden_size=64, bidirectional=True)
        self.fc3 = nn.Linear(128, 2304)

    def forward(self, x):
        x = torch.t(x)  # (len(canonical) x 1)
        x = torch.tensor(x, dtype=torch.int)
        x = self.embedding(x).squeeze(1)
        o, (h_n, c_n) = self.bilstm(x)
        y = self.fc1(o)
        x = self.fc3(o)
        return x, y
    
class AcousticPhoneticLinguistic(nn.Module):
    def __init__(self):
        super().__init__()
        self.Acoustic_encoder = Acoustic_encoder()
        self.Phonetic_encoder = Phonetic_encoder()
        self.Linguistic_encoder = Linguistic_encoder()
        # self.text_to_tensor = text_to_tensor
        # self.tensor_to_text = tensor_to_text
        self.fc1 = nn.Linear(3072, 159, bias=True)
        self.multihead_attn = nn.MultiheadAttention(1536, 16, batch_first=True)

    def forward(self, acoustic, phonetic, linguistic):
        phonetic = self.Phonetic_encoder(phonetic)  # batch x time x 768
        acoustic = self.Acoustic_encoder(acoustic)  # batch x time x 768
        linguistic = self.Linguistic_encoder(linguistic)  # shape [0]: 2304 x len(canon)
        Hv = linguistic[0]
        Hk = linguistic[1]
        acoustic = acoustic.squeeze(0).squeeze(0)
        acoustic = torch.t(acoustic)
        acoustic = acoustic.unsqueeze(0)
        Hq = torch.cat((acoustic, phonetic), 2)
        Hq = Hq
        Hk = Hk.unsqueeze(0)
        Hv = Hv.unsqueeze(0)
        attn_output, attn_output_weights = self.multihead_attn(Hq, Hk, Hv)
        c = attn_output
        before_Linear = torch.cat((c, Hq), 2)
        output = self.fc1(before_Linear)
        return output.squeeze(0)