import inspect

def filter_params(cls:object, params):
    """ This function is used to 

    Args:
        cls (object cls): usually some 
        params (dict or Omegaconf): dict or omegaconf:
            * params should be a dict of only 1 depth
    """
    
    params = dict(params)
    valid_params = {}
    
    sig = inspect.signature(cls.__init__)
    for name, param in sig.parameters.items():
        if name in params:
            valid_params[name] = params[name]
            
    return valid_params


def populate_params(cls:object, params):
    """ This is used to initialize something with only 
        configuration.
    Args:
        cls (object): some class need to be populated
        params (dict or Omegaconf): do it
        
    Returns:
        object populated with params
    """
    valid_params = filter_params(cls, params)
    return cls.__init__(**valid_params)