import numpy as np
# import awkward as ak
# from jet_substructure import calc_substructure
import h5py

def compute_jetmass(four_momenta):
# function to compute jet mass from tranverse momenta (pT) of jet constituents
    jetfour = four_momenta.sum(axis=1)
    jetm = np.sqrt(jetfour[:,-1]**2-(jetfour[:,:-1]**2).sum(-1))
    
    return jetm

def compute_jetpT(four_momenta):
# function to compute jet pT from tranverse momenta (pT) of jet constituents
    jetfour = four_momenta.sum(axis=1)
    jetpT = np.sqrt((jetfour[:,:-2]**2).sum(-1))
    
    return jetpT


def change_coord_jet(four_momenta):
    jetfour = four_momenta.sum(axis=1)

    jetpx = jetfour[:,0]
    jetpy = jetfour[:,1]
    jetpz = jetfour[:,2]
    jete = jetfour[:,3]
    jetpt = np.expand_dims(np.sqrt((jetfour[:,:-2]**2).sum(-1)),-1)

    jeteta = np.expand_dims(0.5*np.log((jete+jetpz)/(jete-jetpz)),-1)
    jetphi = np.expand_dims(np.arctan2(jetpy,jetpx),-1)

    vec = np.concatenate((jetpt,jeteta,jetphi),-1)
    return vec

def change_coord_const(four):
    px = four[:,:,0]
    py = four[:,:,1]
    pz = four[:,:,2]
    e = four[:,:,3]

    pt = np.expand_dims(np.sqrt(px**2+py**2),-1)
    eta = np.expand_dims(0.5*np.log((e+pz)/(e-pz)),-1)
    phi = np.expand_dims(np.arctan2(py,px),-1)

    vec = np.concatenate((pt,eta,phi),-1)
    return vec



def compute_jet_substructure(input_filename, relative=True):
    """ Takes .hdf5 file containing jet constituents and outputs another .hdf5 file with jet substructure information 

    Args:
            input_filename (string): path to input .hdf5 file containing jet constituents
            relative (boolean): input has relative coords 
    """

    input_file = h5py.File(input_filename,'r')
    if relative:
        pt = input_file['ptrel'][:]
        deta = input_file['deta'][:]
        dphi = input_file['dphi'][:]

    else:
        data = input_file['4_momenta'][:]
        p4 = data[:,:,:4] 
        jet = change_coord_jet(p4)
        const = change_coord_const(p4)
        
        pt = const[:,:,0]
        deta = const[:,:,1]-jet[:,1].reshape(-1,1)
        dphi = (const[:,:,2]-jet[:,2].reshape(-1,1) + np.pi) % (2 * np.pi) - np.pi

    particles = ak.zip(
        {
            "pt": pt,
            "eta": deta,
            "phi": dphi,
            "mass": np.zeros_like(pt),
        },
        with_name="Momentum4D",
    )

    # remove zero-padded entries
    particles_mask = ak.mask(particles, particles.pt > 0)

    particles = ak.drop_none(particles_mask)

    substructure_filename = str(input_filename).replace(".hdf5", "_substructure.hdf5")

    # calculate the substructure
    calc_substructure(
        particles=particles,
        R=0.8,
        filename=substructure_filename,
    )

ALPHA = 1e-6
def logit(x):
    """ returns logit of input """
    return np.log(x / (1.0 - x))

def logit_trafo(x):
    local_x = ALPHA + (1. - 2.*ALPHA) * x
    return logit(local_x)

def normalize(x):
    return (x-x.min())/(x.max()-x.min()), x.min(), x.max()

def standardize(x):
    return (x-x.mean())/(x.std()), x.mean(), x.std()

def sigmoid(x):
  return 1 / (1 + np.exp(-x))

def inverse_logit(x):
    """ inverts logit_trafo(), clips result if needed """
    return ((sigmoid(x) - ALPHA) / (1. - 2.*ALPHA))


def preprocess(x, shared_mean=None, shared_std=None):

    if shared_mean is not None and shared_std is not None:
        x_mean, x_std = shared_mean, shared_std
        preproc_x = (x - x_mean) / x_std
    else:
        preproc_x, x_mean, x_std = standardize(x)

    return preproc_x, x_mean, x_std

def inverse_normalize(x, xmin, xmax):
    return x*(xmax-xmin)+xmin

def inverse_standardize(x, mean, std):
    return x*std+mean

def inverse_logit(x):
    """ inverts logit_trafo(), clips result if needed """
    return ((sigmoid(x) - ALPHA) / (1. - 2.*ALPHA))


def postprocess(x, norm=False,logit=False, mean=0, std=0, xmin=0, xmax=0):

    x = inverse_standardize(x,mean,std)

    if logit == True:
        x = inverse_logit(x)
        if norm == True:
            x = inverse_normalize(x,xmin,xmax)


    return x

def get_multiplicity_distribution(dataset):
    counts = (dataset[:, :, 0] != 0).sum(axis=1)
    unique, freqs = np.unique(counts, return_counts=True)
    prob = freqs / freqs.sum()
    return unique, prob