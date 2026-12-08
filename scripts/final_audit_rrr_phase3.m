function final_audit_rrr_phase3()
% Nested residual-kernel CV, native glmnet, source 18 components / 10 folds.
root=fileparts(fileparts(mfilename('fullpath')));base=fullfile(root,'data','processed','final_audit');
addpath(fullfile(root,'references','glmnet_matlab'));
bases=load(fullfile(base,'rrr_residual_bases.mat'));
opts=glmnetSet(struct('alpha',.5,'lambda',.5));
folders=dir(fullfile(base,'*','kernel_bank.mat'));groups={'Choice','Action','ContraVision','IpsiVision'};
for si=1:numel(folders)
 folder=folders(si).folder;d=load(fullfile(folder,'kernel_bank.mat'),'A','discovery','trial_id','eval_nested');
 odd=logical(d.discovery(:));tid=d.trial_id(:);uids=unique(tid(odd));
 rng(9026+si,'twister');perm=randperm(numel(uids));folds=zeros(numel(uids),1);folds(perm)=mod(0:numel(uids)-1,10)+1;
 for gi=1:numel(groups)
  name=groups{gi};target=fullfile(folder,['rrr_nested_' name '.mat']);if exist(target,'file');continue;end
  tic;r=load(fullfile(folder,['rrr_residual_' name '.mat']));R=double(r.R);
  testCols=bases.(['test_' name])+1;B=bases.(['Btest_' name]);Z=full(d.A(:,testCols)*B);
  nr=size(B,2);nu=size(R,2);psum=zeros(nr,nu);pss=psum;py=psum;
  ev=odd&logical(d.eval_nested(:));N=sum(ev);sumY=sum(R(ev,:),1);ssY=sum(R(ev,:).^2,1);
  for fold=1:10
   train=odd&ismember(tid,uids(folds~=fold));test=ev&ismember(tid,uids(folds==fold));
   ztr=Z(train,:);zte=Z(test,:);ytr=R(train,:);yte=R(test,:);
   G=zte'*zte;sumZ=sum(zte,1)';cross=zte'*yte;
   for j=1:nu
    if var(ytr(:,j))<1e-10;continue;end
    fit=glmnet(ztr,ytr(:,j),'gaussian',opts);coef=full(glmnetCoef(fit,.5));w=coef(2:end);
    psum(:,j)=psum(:,j)+cumsum(w.*sumZ);py(:,j)=py(:,j)+cumsum(w.*cross(:,j));
    pss(:,j)=pss(:,j)+diag(cumsum(cumsum(G.*(w*w'),1),2));
   end
  end
  denom=ssY-sumY.^2/N;
  nested_cv=1-((ssY+pss-2*py)-(sumY-psum).^2/N)./denom;nested_cv(:,denom<1e-10)=0;
  [nested_score,nested_rank]=max(nested_cv,[],1);selective=nested_score>.02;
  Wtest=zeros(nr,nu);ztr=Z(odd,:);
  for j=1:nu
   fit=glmnet(ztr,R(odd,j),'gaussian',opts);coef=full(glmnetCoef(fit,.5));Wtest(:,j)=coef(2:end);
  end
  cluster_ids=r.cluster_ids;original_ids=r.original_ids;
  save(target,'nested_cv','nested_score','nested_rank','selective','Wtest','cluster_ids','original_ids','folds','uids','-v7');
  fprintf('%d/%d %s %s: %d / %d selective, %.1fs\n',si,numel(folders),folder,name,sum(selective),nu,toc);
 end
end
end
