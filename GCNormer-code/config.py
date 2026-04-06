import configparser

class Config(object):
    def __init__(self, config_file):
        conf = configparser.ConfigParser()
        try:
            conf.read(config_file)
        except:
            print("loading config: %s failed" % (config_file))

        # Hyper-parameters
        self.epochs = conf.getint("ModelSetup", "epochs")
        self.lr = conf.getfloat("ModelSetup", "lr")
        self.weight_decay = conf.getfloat("ModelSetup", "weight_decay")
        self.nhid = conf.getint("ModelSetup", "nhid")
        self.dropout = conf.getfloat("ModelSetup", "dropout")
        self.no_cuda = conf.getboolean("ModelSetup", "no_cuda")
        self.no_seed = conf.getboolean("ModelSetup", "no_seed")
        self.seed = conf.getint("ModelSetup", "seed")
        self.nb_heads = conf.getint("ModelSetup", "nb_heads")
        self.num_layers = conf.getint("ModelSetup", "num_layers")
        self.max_distance = conf.getint("ModelSetup", "max_distance")
        self.recon_loss_weight = conf.getfloat("ModelSetup", "recon_loss_weight")
        self.info_nce_weight = conf.getfloat("ModelSetup", "info_nce_weight")

        # Dataset
        self.n = conf.getint("DataSetting", "n")
        self.fdim = conf.getint("DataSetting", "fdim")
        self.class_num = conf.getint("DataSetting", "class_num")
        self.structgraph_path = conf.get("DataSetting", "structgraph_path")
        self.data_set = conf.get("DataSetting", "data_set")
